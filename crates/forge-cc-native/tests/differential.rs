//! End-to-end tests, including independently compiled callers and callees.
#![cfg(unix)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const NATIVE: &str = env!("CARGO_BIN_EXE_forge-cc-native");
const CC: &str = if cfg!(target_os = "macos") {
    "clang"
} else {
    "gcc"
};
const LEVELS: [&str; 3] = ["-O0", "-O2", "-O3"];

struct Temp(PathBuf);
impl Temp {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("native-{tag}-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}
fn source(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/c")
        .join(path)
}
fn compile(cc: &str, level: &str, files: &[&Path], out: &Path) {
    let mut cmd = Command::new(cc);
    cmd.env("FORGE_VERIFY_EACH_PASS", "1")
        .args(["-std=c11", level, "-I"])
        .arg(source(""))
        .args(["-DFLAG=42", "-DREMOVED", "-UREMOVED", "-Wall"]);
    if cc == NATIVE
        && files.iter().any(|f| {
            let hosted = [
                "gnu.c",
                "hosted.c",
                "resume.c",
                "binary64.c",
                "features.c",
                "noreturn.c",
            ];
            hosted.iter().any(|name| f.ends_with(name))
        })
    {
        cmd.arg("-fsystem-headers");
    }
    if cc == NATIVE && files.iter().any(|f| f.ends_with("binary64.c")) {
        cmd.arg("-mlong-double-64");
    }
    if out.extension().is_some_and(|x| x == "o") {
        cmd.arg("-c");
    }
    cmd.args(files);
    let math = |f: &&Path| {
        ["binary64.c", "gnu.c", "guarded.c", "rounding.c"]
            .iter()
            .any(|n| f.ends_with(n))
    };
    if files.iter().any(math) {
        cmd.arg("-lm");
    }
    let result = cmd.arg("-o").arg(out).output().unwrap();
    assert!(
        result.status.success(),
        "{cmd:?}\n{}",
        String::from_utf8_lossy(&result.stderr)
    );
}
fn execute(exe: &Path, args: &[&str]) -> (i32, Vec<u8>) {
    let output = Command::new(exe).args(args).output().unwrap();
    (
        output.status.code().expect("program terminated by signal"),
        output.stdout,
    )
}
fn compare(input: &Path, tag: &str, args: &[&[&str]]) {
    compare_to(CC, input, tag, args);
}
/// The compiler for what GCC does otherwise: the previous value of `__atomic_test_and_set` not
/// brought to 0 or 1, no size of an object at `-O0`, libatomic for compound assignments to
/// atomic floats, and no byte order mark before a response file.
fn clang() -> &'static str {
    let runs = |cc: &&str| {
        Command::new(cc)
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
    };
    ["clang", "clang-23", "clang-21", "clang-19", "clang-18"]
        .into_iter()
        .find(runs)
        .expect("no clang to compare with")
}
fn compare_to(cc: &str, input: &Path, tag: &str, args: &[&[&str]]) {
    let t = Temp::new(tag);
    let native = t.0.join("native");
    let oracle = t.0.join("oracle");
    for level in LEVELS {
        compile(cc, level, &[input], &oracle);
        compile(NATIVE, level, &[input], &native);
        for argv in args {
            assert_eq!(
                execute(&native, argv),
                execute(&oracle, argv),
                "{input:?} {level} {argv:?}"
            );
        }
    }
}
#[test]
fn arithmetic() {
    compare(&source("arithmetic.c"), "arithmetic", &[&[]]);
}
#[test]
fn control() {
    compare(&source("control.c"), "control", &[&[]]);
}
#[test]
fn macros() {
    compare(&source("macros.c"), "macros", &[&[]]);
}
#[test]
fn optional_variadic_tokens_and_counter_prescan() {
    for name in ["variadic_macros.c", "counter.c"] {
        compare(&source(name), name, &[&[]]);
    }
}
#[test]
fn programs() {
    compare(
        &source("../../../forge-llvm-ir/tests/c/programs.c"),
        "programs",
        &[&[]],
    );
}
#[test]
fn kernels() {
    compare(
        &source("../../bench/kernels.c"),
        "kernels",
        &[&["crc32", "123"], &["matrix", "123"], &["runs", "123"]],
    );
}
#[test]
fn binary64_libc_calls() {
    compare(&source("binary64.c"), "binary64", &[&[]]);
}

#[test]
fn binary64_import_linkage() {
    let dir = Temp::new("binary64-linkage");
    let src = dir.0.join("binary64.c");
    let exe = dir.0.join("test");
    // No file-scope declaration of floorl. Exercise the call and a relocation.
    fs::write(
        &src,
        r#"
int main(void) {
    extern long double floorl(long double);
    static long double (*round_down)(long double) = floorl;
    volatile long double x = 2.5L;
    return floorl(x) != 2 || round_down(x) != 2;
}
"#,
    )
    .unwrap();
    for level in LEVELS {
        compile(NATIVE, level, &[&src], &exe);
        assert_eq!(execute(&exe, &[]), (0, vec![]), "{level}");
    }

    // A private object can coexist with the libm import. A dead inline
    // definition does not require the incompatible floorl boundary.
    #[cfg(target_os = "linux")]
    for code in [
        "static int round = 42; long double roundl(long double); int main(void) { return roundl(2.5L) != 3 || round != 42; }",
        "long double floorl(long double); static inline long double f(long double x) { return floorl(x); } double floor(double x) { return 3; } int main(void) { return floor(2.5) != 3; }",
    ] {
        fs::write(&src, code).unwrap();
        for level in LEVELS {
            compile(NATIVE, level, &[&src], &exe);
            assert_eq!(execute(&exe, &[]), (0, vec![]), "{level} {code}");
        }
    }

    // Final linkage wins even when the definition follows the call.
    let other = dir.0.join("other.c");
    fs::write(
        &other,
        "long double adjust(long double x) { return x + 1; }
         long double faddl(long double x, long double y) { return x + y; }",
    )
    .unwrap();
    fs::write(
        &src,
        r#"
long double adjust(long double);
long double faddl(long double, long double);
static const char shared[] = "%Lf";
long double floorl(long double);
long double modfl(long double, long double *);
double modf(double x, double *p) { return 0; }
int sscanf(const char *, const char *, ...);
int asprintf(char **, const char *, ...);
long double roundevenl(long double);
int main(void) {
    long double x = 2.5L;
    const char *fmt = "%Lf";
    return floorl(x) != 3.5L || sscanf("", fmt, &x) != 17
        || sscanf("", "%Lf", (void *)&x) != 17 || asprintf(0, "%Lf", x) != 17
        || roundevenl(x) != 19 || faddl(x, x) != 5
        || sscanf("shared", shared, &x) != 17;
}
long double floorl(long double x) { return adjust(x); }
long double roundevenl(long double x) { return 19; }
int asprintf(char **p, const char *fmt, ...) { return fmt[1] == 'L' ? 17 : 0; }
int sscanf(const char *s, const char *fmt, ...) {
    if (*s && fmt != shared) return 0;
    return fmt[1] == 'L' ? 17 : 0;
}
"#,
    )
    .unwrap();
    for level in LEVELS {
        compile(NATIVE, level, &[&src, &other], &exe);
        assert_eq!(execute(&exe, &[]), (0, vec![]), "{level}");
    }
}

#[test]
fn binary64_weak_import_stays_optional() {
    use object::{Object, ObjectSymbol};
    let dir = Temp::new("binary64-weak");
    let src = dir.0.join("weak.c");
    let obj = dir.0.join("weak.o");
    fs::write(
        &src,
        r#"
double floor(double);
extern long double floorl(long double) __attribute__((weak));
long double f(long double x) { return floorl ? floorl(x) : x; }
"#,
    )
    .unwrap();
    for target in ["aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu"] {
        for level in LEVELS {
            let status = Command::new(NATIVE)
                .args([
                    "--target",
                    target,
                    level,
                    "-fsystem-headers",
                    "-mlong-double-64",
                    "-c",
                ])
                .arg(&src)
                .arg("-o")
                .arg(&obj)
                .status()
                .unwrap();
            assert!(status.success());
            let bytes = fs::read(&obj).unwrap();
            let file = object::File::parse(&*bytes).unwrap();
            let sym = file.symbol_by_name("floor").unwrap();
            assert!(sym.is_undefined() && sym.is_weak());
            assert!(file.symbol_by_name("floorl").is_none());
        }
    }
}

#[test]
fn binary64_system_prototype_requires_an_adapter() {
    let dir = Temp::new("binary64-header");
    let include = dir.0.join("usr/include");
    fs::create_dir_all(&include).unwrap();
    // This name is not in the fallback list for hand-written declarations.
    fs::write(
        include.join("math.h"),
        "long double fmaximum_magl(long double, long double);",
    )
    .unwrap();
    let src = dir.0.join("use.c");
    let obj = dir.0.join("use.o");
    for (usage, accepted) in [
        ("int f(void) { return 0; }", true),
        (
            "long double fmaximum_magl(long double x, long double y) { return x; }",
            true,
        ),
        (
            "long double (*p)(long double, long double) = fmaximum_magl;",
            false,
        ),
    ] {
        fs::write(&src, format!("#include <math.h>\n{usage}")).unwrap();
        let out = Command::new(NATIVE)
            .args(["--target", "aarch64-unknown-linux-gnu", "--sysroot"])
            .arg(&dir.0)
            .args(["-fsystem-headers", "-mlong-double-64", "-c"])
            .arg(&src)
            .arg("-o")
            .arg(&obj)
            .output()
            .unwrap();
        let message = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.success(), accepted, "{usage}: {message}");
        if accepted {
            fs::remove_file(&obj).unwrap();
        } else {
            assert!(
                message.contains("use.c:2:")
                    && message.contains("fmaximum_magl")
                    && message.contains("unsupported platform ABI"),
                "{message}"
            );
            assert!(!obj.exists());
        }
    }
}

#[test]
fn binary64_unsafe_imports_are_diagnosed() {
    let dir = Temp::new("binary64-errors");
    let src = dir.0.join("bad.c");
    let obj = dir.0.join("bad.o");
    for (name, code) in [
        (
            "__iscanonicall",
            "int __iscanonicall(long double); int f(long double x) { return __iscanonicall(x); }",
        ),
        (
            "__iscanonicall",
            "int __iscanonicall(long double); int f(double x) { return sizeof(x) == sizeof(float) ? 1 : __iscanonicall(x); }",
        ),
        (
            "__iscanonicall",
            "int __iscanonicall(long double); int (*p)(long double) = __iscanonicall;",
        ),
        (
            "__issignalingl",
            "double __issignalingl(long double); double f(void) { return __issignalingl(1.L); }",
        ),
        (
            "__iseqsigl",
            "int __iseqsigl(long double, int); int f(void) { return __iseqsigl(1.L, 1); }",
        ),
        (
            "floorl",
            "long double floorl(long double); double floor(double x) { return (long)x; } long double f(long double x) { return floorl(x); }",
        ),
        (
            "floorl",
            "long double floorl(long double); long double (*p)(long double) = floorl; double floor(double x) { return x; }",
        ),
        (
            "frexpl",
            "long double frexpl(long double, int *); double frexp(double, double *); long double f(int *p) { return frexpl(3, p); }",
        ),
        (
            "modfl",
            "long double modfl(long double, int *); long double f(int *p) { return modfl(3, p); }",
        ),
        (
            "remquol",
            "long double remquol(long double, long double, int *); long double f(int *p) { return remquol(3, 2, p); }",
        ),
        (
            "sscanf",
            "int sscanf(const char *, const char *, ...); int f(const char *fmt, long double *x) { return sscanf(\"1\", fmt, x); }",
        ),
        (
            "floorl",
            r#"long double floorl(long double); static inline long double f(long double x){return floorl(x);} double floor(double x){return 3;} long double g(void){return f(1);}"#,
        ),
        (
            "roundl",
            r#"int round; long double roundl(long double); long double f(void){return roundl(1);}"#,
        ),
        (
            "roundl",
            r#"static int x __asm__("round"); long double roundl(long double); long double f(void){return roundl(1);}"#,
        ),
        (
            "asprintf",
            r#"int asprintf(char **,const char *,...); int f(char **s,const char *fmt){return asprintf(s,fmt,2.L);}"#,
        ),
        (
            "strfmon",
            r#"long strfmon(char *,unsigned long,const char *,...); long f(char *s){return strfmon(s,42,"%Ln",2.L);}"#,
        ),
        (
            "strfmon_l",
            r#"long strfmon_l(char *,unsigned long,void *,const char *,...); long f(char *s){return strfmon_l(s,42,0,"%Ln",2.L);}"#,
        ),
        (
            "qgcvt",
            r#"char *qgcvt(long double,int,char *); char *f(char *s){return qgcvt(2.L,4,s);}"#,
        ),
        (
            "roundevenl",
            r#"long double roundevenl(long double); long double f(void){return roundevenl(2.L);}"#,
        ),
        (
            "llogbl",
            r#"long llogbl(long double); long f(void){return llogbl(2.L);}"#,
        ),
        (
            "j0l",
            r#"long double j0l(long double); long double f(void){return j0l(2.L);}"#,
        ),
        (
            "dreml",
            r#"long double dreml(long double, long double); long double f(void){return dreml(2.L, 2.L);}"#,
        ),
        (
            "scalbl",
            r#"long double scalbl(long double, long double); long double f(void){return scalbl(2.L, 2.L);}"#,
        ),
        (
            "significandl",
            r#"long double significandl(long double); long double f(void){return significandl(2.L);}"#,
        ),
        (
            "gammal",
            r#"long double gammal(long double); long double f(void){return gammal(2.L);}"#,
        ),
        (
            "fmaximuml",
            r#"long double fmaximuml(long double, long double); long double f(void){return fmaximuml(2.L, 2.L);}"#,
        ),
        (
            "faddl",
            r#"float faddl(long double, long double); float f(void){return faddl(2.L, 2.L);}"#,
        ),
        (
            "sscanf",
            r#"int sscanf(const char *, const char *, ...); int f(const char *fmt, void *p){return sscanf("7", (const char *)fmt, p);}"#,
        ),
        (
            "scanf",
            r#"int scanf(const char *, ...); int f(const char *fmt, long double *p){return scanf(fmt, (char *)p);}"#,
        ),
        (
            "__isoc23_fscanf",
            r#"int __isoc23_fscanf(void *, const char *, ...); int f(void *p){static char fmt[]="%Lf"; return __isoc23_fscanf(0, fmt, p);}"#,
        ),
        (
            "fscanf",
            r#"int fscanf(void *, const char *, ...); int f(int n, const char *fmt, void *p){return fscanf(0, n ? "%Lf" : fmt, p);}"#,
        ),
        (
            "canonicalizel",
            r#"int canonicalizel(long double *, const long double *); int f(long double *p){return canonicalizel(p,p);}"#,
        ),
        (
            "fromfpl",
            r#"long fromfpl(long double, int, unsigned); long f(void){return fromfpl(2.L,1,1);}"#,
        ),
        (
            "strtof64x",
            r#"long double strtof64x(const char *, char **); long double f(void){return strtof64x("1",0);}"#,
        ),
        (
            "strfromf64x",
            r#"int strfromf64x(char *, unsigned long, const char *, long double); int f(char *p){return strfromf64x(p,8,"%g",2.L);}"#,
        ),
        (
            "j1l",
            r#"long double j1l(long double); long double f(void){return j1l(2.L);}"#,
        ),
        (
            "y0l",
            r#"long double y0l(long double); long double f(void){return y0l(2.L);}"#,
        ),
        (
            "y1l",
            r#"long double y1l(long double); long double f(void){return y1l(2.L);}"#,
        ),
        (
            "exp2m1l",
            r#"long double exp2m1l(long double); long double f(void){return exp2m1l(2.L);}"#,
        ),
        (
            "sinpil",
            r#"long double sinpil(long double); long double f(void){return sinpil(2.L);}"#,
        ),
        (
            "ceilf64x",
            r#"long double ceilf64x(long double); long double f(void){return ceilf64x(2.L);}"#,
        ),
        (
            "sqrtf64x",
            r#"long double sqrtf64x(long double); long double f(void){return sqrtf64x(2.L);}"#,
        ),
        (
            "jnl",
            r#"long double jnl(int,long double); long double f(void){return jnl(1,2.L);}"#,
        ),
        (
            "ynl",
            r#"long double ynl(int,long double); long double f(void){return ynl(1,2.L);}"#,
        ),
        (
            "fsubl",
            r#"float fsubl(long double,long double); float f(void){return fsubl(2.L,1.L);}"#,
        ),
        (
            "fmull",
            r#"float fmull(long double,long double); float f(void){return fmull(2.L,1.L);}"#,
        ),
        (
            "fdivl",
            r#"float fdivl(long double,long double); float f(void){return fdivl(2.L,1.L);}"#,
        ),
        (
            "fsqrtl",
            r#"float fsqrtl(long double); float f(void){return fsqrtl(2.L);}"#,
        ),
        (
            "daddl",
            r#"double daddl(long double,long double); double f(void){return daddl(2.L,1.L);}"#,
        ),
        (
            "fminimuml",
            r#"long double fminimuml(long double,long double); long double f(void){return fminimuml(2.L,1.L);}"#,
        ),
        (
            "qecvt",
            r#"char * qecvt(long double,int,int *,int *); char * f(void){return qecvt(2.L,4,0,0);}"#,
        ),
        (
            "qfcvt",
            r#"char * qfcvt(long double,int,int *,int *); char * f(void){return qfcvt(2.L,4,0,0);}"#,
        ),
        (
            "floorf64x",
            r#"long double floorf64x(long double); long double f(void){return floorf64x(2.L);}"#,
        ),
    ] {
        fs::write(&src, format!("\n{code}")).unwrap();
        for arch in ["aarch64", "x86_64"] {
            for level in LEVELS {
                let out = Command::new(NATIVE)
                    .args([
                        "--target",
                        &format!("{arch}-unknown-linux-gnu"),
                        level,
                        "-c",
                        "-fsystem-headers",
                        "-mlong-double-64",
                    ])
                    .arg(&src)
                    .arg("-o")
                    .arg(&obj)
                    .output()
                    .unwrap();
                let message = String::from_utf8_lossy(&out.stderr);
                assert_eq!(
                    out.status.code(),
                    Some(1),
                    "{arch} {level} {code} {message}"
                );
                assert!(
                    message.contains("bad.c:2:")
                        && message.contains("binary64")
                        && message.contains(name),
                    "{message}"
                );
                assert!(!obj.exists());
            }
        }
    }
}

#[test]
fn c_extensions_and_atomics() {
    let dir = Temp::new("extensions");
    let exe = dir.0.join("extensions");
    for level in LEVELS {
        for cc in [CC, NATIVE] {
            compile(cc, level, &[&source("compatibility.c")], &exe);
            assert_eq!(execute(&exe, &[]), (0, vec![]), "{cc} {level}");
        }
    }
}

#[test]
fn multi_file_abi() {
    let t = Temp::new("abi");
    let (a, b) = (source("caller.c"), source("callee.c"));
    let (oracle, test) = (t.0.join("oracle"), t.0.join("test"));
    let (left, right) = (t.0.join("left.o"), t.0.join("right.o"));
    for level in LEVELS {
        compile(CC, level, &[&a, &b], &oracle);
        let expected = execute(&oracle, &[]);
        compile(NATIVE, level, &[&a, &b], &test);
        assert_eq!(execute(&test, &[]), expected, "both {level}");
        for (c1, c2) in [(NATIVE, CC), (CC, NATIVE)] {
            compile(c1, level, &[&a], &left);
            compile(c2, level, &[&b], &right);
            compile(CC, level, &[&left, &right], &test);
            assert_eq!(
                execute(&test, &[]),
                expected,
                "caller={c1} callee={c2} {level}"
            );
        }
    }
}
#[test]
#[cfg(target_arch = "aarch64")]
fn empty_members_and_flexible_arrays_in_fp_records() {
    let dir = Temp::new("hfa");
    let source = source("../hfa-aarch64.c");
    let caller = dir.0.join("caller.o");
    let callee = dir.0.join("callee.o");
    let definition = dir.0.join("callee.c");
    fs::write(
        &definition,
        "#define CALLEE\n#include \"../hfa-aarch64.c\"\n",
    )
    .unwrap();
    let exe = dir.0.join("hfa");
    for level in ["-O0", "-O1", "-O2", "-O3"] {
        for (left, right) in [(NATIVE, CC), (CC, NATIVE)] {
            compile(left, level, &[&source], &caller);
            compile(right, level, &[&definition], &callee);
            compile(CC, level, &[&caller, &callee], &exe);
            assert_eq!(execute(&exe, &[]).0, 0, "{left} -> {right} {level}");
        }
    }
}

#[test]
fn cross_objects() {
    let t = Temp::new("cross");
    for (triple, machine) in [
        ("aarch64-apple-darwin", 0),
        ("aarch64-unknown-linux-gnu", 183),
        ("x86_64-unknown-linux-gnu", 62),
    ] {
        let out = t.0.join("out.o");
        let status = Command::new(NATIVE)
            .env("FORGE_VERIFY_EACH_PASS", "1")
            .args(["--target", triple, "-O2", "-c"])
            .arg(source("caller.c"))
            .arg("-o")
            .arg(&out)
            .status()
            .unwrap();
        assert!(status.success());
        let bytes = fs::read(out).unwrap();
        if machine == 0 {
            assert_eq!(&bytes[..8], &[0xcf, 0xfa, 0xed, 0xfe, 12, 0, 0, 1]);
        } else {
            assert_eq!(&bytes[..6], b"\x7fELF\x02\x01");
            assert_eq!(bytes[18], machine);
        }
    }
}
#[test]
fn reject_unsupported_syntax() {
    let t = Temp::new("reject");
    let src = t.0.join("bad.c");
    let out = t.0.join("bad.o");
    for bad in [
        "#error fail here",
        "#if 0\nint x;",
        "int f(void) { asm(\"unknown_opcode\"); }",
        "template<class T> T foo(T x){return x;}",
        "int f(void) { return ({int x=1; x + ;}); }",
        "int f(void) { void *p=&&absent; goto *p; }",
        "int f(void) { goto missing; }",
        "int f(void) { const int k=3; k=4; return k; }",
        "int f(int k) { int x[2][k]; return sizeof(x); }",
        "int f(int k) { static int x[k]; return 0; }",
        "void f(int n) { int x[n]; (sizeof x) = 0; }",
        "int f(int k) { int x[k] = {1}; return 0; }",
        "#line -1\nint a;",
        "#line 2147483648\nint a;",
        "void f(int x){__asm__(\"\"::\"m\"(x+1));}",
        "void f(const int x){__asm__(\"\" : \"=m\"(x));}",
        "void f(int x){__asm__(\"nop\" : \"=m\"(x));}",
        "void f(void){_Thread_local int a;}",
        "extern _Thread_local int n; int n;",
        "_Thread_local int n; int *p=&n;",
        "struct X { unsigned x:33; };",
        "struct S; int f(void) { return sizeof(struct S); }",
        "struct S; struct S make(void); void f(void) { make(); }",
        "typedef enum E E; typedef E F; F x;",
        "typedef enum E E; enum E { A }; typedef enum Other { B } E;",
        "int f(void) { return sizeof(void); }",
        "long long double x;",
        "#include <stdarg.h>\nint f(int k){va_list a;va_start(a,k);return 0;}",
        "#include <stdarg.h>\nint f(int k,...){va_list a;va_start(a,k);return va_arg(a,short);}",
        "int f(int x){int x=4;return x;}",
        "int f(const int *x){int *p=x;return *p;}",
        "int f(int *p){p-=p;return 0;}",
        "int *p; int *q=p;",
        "struct S{int a:3;}; int f(struct S x){return sizeof(x.a);}",
        "_Atomic float k;",
        "void f(int *p) {const int x=1; __atomic_load(p,&x,0);}",
        "void f(int *p, const int *q){__atomic_store(q,p,5);}",
        "void f(int *p, double *q){__atomic_exchange(p,q,p,0);}",
        "struct S { char b[7]; }; void f(struct S *x){ struct S y; __atomic_load(x,&y,0); }",
        "#include <stdatomic.h>\n_Atomic int k; int f(void){return atomic_load_explicit(&k,memory_order_release);}",
        "#include <stdatomic.h>\n_Atomic int k; void f(void){atomic_store_explicit(&k,2,memory_order_acquire);}",
        "#include <stdatomic.h>\n_Atomic int k; int f(void){int e=0;return atomic_compare_exchange_weak_explicit(&k,&e,1,memory_order_release,memory_order_acquire);}",
        "#include <stdatomic.h>\n_Atomic int k; int f(int n){return atomic_load_explicit(&k,&n);}",
        "int a[3]={[1 ... 3]=9};",
        "int a[3]={[2 ... 1]=9};",
        "int k=0x1.p;",
        "int g(int (__attribute__((aligned(8))) *p));",
        "typedef int F; double on(double(F),int k); int g(void){return on(1.5,3);}",
        "double on(double(__attribute__((unused)) double),int k); int g(void){return on(1.5,3);}",
        "int g(void){_Atomic(int) n=0; int *p=&n;return *p;}",
        "int g(void){_Atomic(int *) p=0; p+=2;return 0;}",
        "int g(void){return __builtin_frame_address(1)!=0;}",
        "int f(int i) { switch(i) {case 1: case 1: return 0;} return 1; }",
        "int f(int a); double f(int b);",
        "double on(double(double), int); int main(void){return on(1.5, 3);}",
        "int cb(int()); int f(void){return cb(42);}",
        "int main(void){return mystery(123);}",
    ] {
        fs::write(&src, bad).unwrap();
        let r = Command::new(NATIVE)
            .arg("-c")
            .arg(&src)
            .arg("-o")
            .arg(&out)
            .output()
            .unwrap();
        assert_eq!(
            r.status.code(),
            Some(1),
            "{bad}: {}",
            String::from_utf8_lossy(&r.stderr)
        );
        assert!(r.stderr.starts_with(b"forge-cc-native: ") && !out.exists());
    }
}
#[test]
fn bit_fields() {
    compare(&source("bits.c"), "bits", &[&[]]);
}

#[test]
fn object_emission_needs_no_external_compiler() {
    let dir = Temp::new("standalone");
    let obj = dir.0.join("standalone.o");
    let status = Command::new(NATIVE)
        .env("PATH", &dir.0)
        .env("FORGE_VERIFY_EACH_PASS", "1")
        .args(["-std=c99", "-O1", "-c"])
        .arg(source("arithmetic.c"))
        .arg("-o")
        .arg(&obj)
        .status()
        .unwrap();
    assert!(status.success());
    assert!(fs::metadata(obj).unwrap().len() > 0);
}

#[test]
fn initializers() {
    compare(&source("initializers.c"), "initializers", &[&[]]);
}

#[test]
fn packed_layout_and_modes() {
    compare(&source("layout.c"), "layout", &[&[]]);
}

#[test]
fn union_member_switches() {
    compare(&source("unions.c"), "unions", &[&[]]);
}

#[test]
fn union_switch_after_enclosing_copy() {
    // A copy must still initialize the siblings around the reset union.
    let dir = Temp::new("copy-switch");
    let src = dir.0.join("copy.c");
    fs::write(
        &src,
        r#"
struct Item { int x; union { int a; char c[4]; } u; int y; };
struct Outer { struct Item item; };
int main(void) {
    struct Item orig = {1, {.a = -1}, 2};
    struct Outer o = {.item = orig, .item.u.a = -1, .item.u.c[2] = 5};
    return o.item.x != 1 || o.item.y != 2 || o.item.u.c[0] != 0 || o.item.u.c[2] != 5;
}
"#,
    )
    .unwrap();
    let exe = dir.0.join("test");
    for level in LEVELS {
        compile(NATIVE, level, &[&src], &exe);
        assert_eq!(execute(&exe, &[]), (0, vec![]), "{level}");
    }
}

#[test]
fn extensions() {
    compare(&source("extensions.c"), "gnu-extensions", &[&[]]);
}

#[test]
fn system_headers() {
    compare(&source("hosted.c"), "hosted", &[&[]]);
}

#[test]
fn numbers_and_types_of_a_later_gcc() {
    compare(&source("gnu.c"), "gnu", &[&[]]);
    // glibc dispatches signbit with sizeof on targets advertising GCC 4.2.
    let dir = Temp::new("signbit-dispatch");
    let code = "int f(double x) { return sizeof(x) == sizeof(double) ? __builtin_signbit(x) : __builtin_signbitl(x); }";
    for level in LEVELS {
        cross_object(&dir, code, "aarch64-unknown-linux-gnu", level);
    }
}
#[test]
fn independent_and_dependent_columns() {
    compare(&source("reduction.c"), "reduction", &[&[]]);
}

#[test]
fn nested_members_and_designators() {
    compare(&source("nested.c"), "nested", &[&[]]);
}

#[test]
fn include_next_and_line_control() {
    let dir = Temp::new("include-next");
    let a = dir.0.join("a");
    let b = dir.0.join("b");
    fs::create_dir(&a).unwrap();
    fs::create_dir(&b).unwrap();
    fs::write(a.join("part.h"), "#include_next <part.h>\n").unwrap();
    fs::write(b.join("part.h"), "#define NUMBER 37\n").unwrap();
    let input = dir.0.join("line.c");
    fs::write(
        &input,
        r#"
#define part another
#define WHICH(x) x
#define STDIO_HEADER <stdio.h>
#line 1 "virtual/path.h"
#if __has_include(<part.h>) && __has_include(WHICH(STDIO_HEADER)) && __has_include("line.c")
#include <part.h>
#else
#error header missing
#endif
#warning check-warning
#include <stdio.h>
#line NUMBER "virtual.c"
int main(void){printf("%s %d\n",__FILE__,__LINE__);}
"#,
    )
    .unwrap();
    let exe = dir.0.join("test");
    let output = Command::new(NATIVE)
        .arg("-I")
        .arg(&dir.0)
        .arg("-I")
        .arg(a)
        .arg("-I")
        .arg(b)
        .arg(&input)
        .arg("-o")
        .arg(&exe)
        .output()
        .unwrap();
    let diagnostics = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && diagnostics.contains("check-warning"),
        "{diagnostics}"
    );
    assert_eq!(execute(&exe, &[]), (0, b"virtual.c 37\n".to_vec()));
}

#[test]
fn aliases_from_separate_objects() {
    let dir = Temp::new("aliases");
    let source = dir.0.join("symbols.c");
    let caller = dir.0.join("use.c");
    fs::write(
        &source,
        r#"
__attribute__((visibility("hidden"))) int seed = 41;
extern int other __attribute__((alias("seed")));
int add(int n) { return n+seed; }
int alias(int n) __attribute__((weak, alias("add")));
extern int alias(int), other;
int second(int) __attribute__((weak));
int second(int) __attribute__((alias("add")));
int use(void) { return alias(1) + second(1) + other; }
"#,
    )
    .unwrap();
    fs::write(
        &caller,
        r#"
extern int alias(int), other, use(void);
int main(void) { return alias(1) != 42 || other != 41 || use() != 125; }
"#,
    )
    .unwrap();
    let obj = dir.0.join("symbols.o");
    let exe = dir.0.join("test");
    compile(NATIVE, "-O2", &[&source], &obj);
    compile(CC, "-O2", &[&caller, &obj], &exe);
    assert_eq!(execute(&exe, &[]), (0, vec![]));
}

#[test]
fn long_double_modes() {
    let dir = Temp::new("long-double");
    let src = dir.0.join("precision.c");
    let obj = dir.0.join("precision.o");
    let check = |target: &str, flags: &[&str], code: &str, ok: bool| {
        fs::write(&src, code).unwrap();
        let out = Command::new(NATIVE)
            .env("FORGE_VERIFY_EACH_PASS", "1")
            .args(["--target", target, "-O3", "-c"])
            .args(flags)
            .arg(&src)
            .arg("-o")
            .arg(&obj)
            .output()
            .unwrap();
        assert_eq!(
            out.status.code(),
            Some(if ok { 0 } else { 1 }),
            "{target} {flags:?} {code} {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(obj.exists(), ok);
        if ok {
            fs::remove_file(&obj).unwrap();
        }
    };
    let narrow = r#"
#include <float.h>
_Static_assert(sizeof(long double) == 8 && LDBL_MANT_DIG == 53, "double");
long double twice(long double a) { return a * 2.0L; }
"#;
    check("aarch64-apple-darwin", &[], narrow, true);
    for target in ["aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu"] {
        check(target, &["-mlong-double-64"], narrow, true);
        let hosted = ["-mlong-double-64", "-fsystem-headers"];
        let dynamic = r#"
int printf(const char *, ...);
int f(const char *fmt) { return printf(fmt, 1.0L); }
"#;
        check(target, &hosted, dynamic, false);
        let unadapted = "long double j0l(long double); long double f(void) { return j0l(1.L); }";
        check(target, &hosted, unadapted, false);
        check(target, &["-mlong-double-64"], unadapted, true);
        check(
            target,
            &["-mlong-double-64", "-fsystem-headers", "-fno-builtin"],
            unadapted,
            true,
        );
        check(
            target,
            &["-mlong-double-64", "-fsystem-headers", "-fno-builtin"],
            dynamic,
            true,
        );
        check(
            target,
            &hosted,
            &format!("{dynamic}\nint printf(const char *fmt, ...) {{ return 42; }}"),
            true,
        );

        check(
            target,
            &[],
            r#"
struct Packet { char tag; long double value; };
_Static_assert(sizeof(struct Packet) == 32, "layout");
_Static_assert(_Alignof(long double) == 16, "alignment");
extern long double convert(int);
"#,
            true,
        );
        for bad in [
            "long double f(int i) { return i; }",
            "int f(long double n) { return n; }",
            "long double ld(int); void f(void) { ld(2); }",
            "int f(long double *p) {return (int)*p;}",
            "double f(void) { return 1.0L; }",
        ] {
            check(target, &[], bad, false);
        }
    }
}

#[test]
fn c11_and_gnu_expressions_and_layout() {
    compare(&source("conformance.c"), "conformance", &[&[]]);
}

#[test]
fn bounded_bit_access_and_volatile_polling() {
    let dir = Temp::new("memory");
    let (obj, exe) = (dir.0.join("access.o"), dir.0.join("test"));
    let harness = source("../memory.c");
    for level in LEVELS {
        for cc in [CC, NATIVE] {
            compile(cc, level, &[&source("callee.c")], &obj);
            compile(CC, level, &[&harness, &obj], &exe);
            assert_eq!(execute(&exe, &[]), (0, b"175 1\n".to_vec()), "{cc} {level}");
        }
    }
}

#[test]
fn reject_unmodeled_semantics() {
    let dir = Temp::new("unsupported");
    let src = dir.0.join("case.c");
    let obj = dir.0.join("case.o");
    let cases = [
        (
            "empty record by value",
            "struct E {}; int f(struct E x){return 1;}",
        ),
        ("incomplete type", "int f(void){return sizeof(int[]);}"),
        ("outside array", "int a[0] = { 1 };"),
        (
            "modifiable lvalue",
            "struct S { int x; }; void f(struct S s) { ((struct S)s).x = 3; }",
        ),
        (
            "modifiable lvalue",
            "struct S { struct { int x; } n; }; void f(struct S s) { ++((struct S)s).n.x; }",
        ),
        (
            "returns_twice",
            "int sigsetjmp(void *, int); int f(void *p){int (*fn)(void *,int) = sigsetjmp; return fn(p,1);}",
        ),
        (
            "returns_twice",
            "int __sigsetjmp(void *, int); static int (*fn)(void *,int) = &__sigsetjmp; int f(void *p){return fn(p,0);}",
        ),
        (
            "returns_twice",
            "int again(void); int (*fn)(void) = again; int again(void) __attribute__((returns_twice));",
        ),
        (
            "destructor",
            "void finish(void) __attribute__((destructor(65536)));",
        ),
        (
            "cleanup",
            "void clean(double*); void f(void){int n __attribute__((cleanup(clean)))=1;}",
        ),
        (
            "cleanup",
            "void clean(int*); void f(void){goto skip; int n __attribute__((cleanup(clean)))=1; skip: return;}",
        ),
        (
            "cleanup",
            "void clean(int*); void f(int k){switch(k){ case 1: ; int n __attribute__((cleanup(clean)))=1; case 2: return; }}",
        ),
        (
            "vector_size",
            "typedef int Vec __attribute__((__vector_size__(32)));",
        ),
        (
            "constructor",
            "__attribute__((constructor)) inline void start(void){}",
        ),
        ("mode", "void f(void) __attribute__((mode(word)));"),
        ("mode", "struct X { float x __attribute__((mode(word))); };"),
        ("aligned", "enum E { A __attribute__((aligned(16))) };"),
        ("weak", "void f(void) { int n __attribute__((weak)); }"),
        ("mode", "enum E { A } __attribute__((mode(word)));"),
        ("aligned", "int f(int x __attribute__((aligned(16))));"),
        (
            "#pragma GCC visibility",
            "#pragma GCC visibility push(unknown)\nint x;",
        ),
        ("#pragma GCC visibility", "#pragma GCC visibility pop\n"),
        (
            "'optimize' with option 'O0'",
            "__attribute__((optimize(\"O0\"))) void f(char *p) { *p = 0; }",
        ),
        (
            "'optimize' with option '-O0'",
            "__attribute__((__optimize__(\"no-tree-vectorize,-O0\"))) void f(char *p) { *p = 0; }",
        ),
        (
            "'optimize' with option '0'",
            "void f(char *p) __attribute__((optimize(0)));",
        ),
        (
            "#pragma GCC optimize",
            "#pragma GCC push_options\n#pragma GCC optimize (\"O0\")\nvoid f(char *p) { *p = 0; }\n#pragma GCC pop_options",
        ),
        (
            "#pragma GCC optimize",
            "_Pragma(\"GCC optimize(\\\"-O0\\\")\") void f(char *p) { *p = 0; }",
        ),
        ("#pragma GCC optimize", "#pragma GCC optimize 0\nint x;"),
        (
            "section",
            "void f(void){ int n __attribute__((section(\"data\"))); }",
        ),
        (
            "layout-only",
            "int f(double x) { return __builtin_signbitl(x); }",
        ),
        (
            "in a record",
            "struct z { double _Complex v; }; double norm(struct z); double f(struct z *p) { return norm(*p); }",
        ),
        (
            "in a record",
            "struct z { __float128 v; }; struct z f(struct z *p) { return *p; }",
        ),
        (
            "variadic",
            "struct z { double _Complex v; }; int g(int, ...); int f(struct z *p) { return g(1, *p); }",
        ),
    ];
    for target in [
        "aarch64-apple-darwin",
        "aarch64-unknown-linux-gnu",
        "x86_64-unknown-linux-gnu",
    ] {
        for level in LEVELS {
            for (message, code) in cases {
                let supported = match message {
                    "vector_size" => "x86_64-unknown-linux-gnu",
                    // Its long double is a double.
                    "layout-only" => "aarch64-apple-darwin",
                    _ => "",
                };
                if target == supported {
                    continue;
                }
                fs::write(&src, code).unwrap();
                let result = Command::new(NATIVE)
                    .args(["--target", target, level, "-c"])
                    .arg(&src)
                    .arg("-o")
                    .arg(&obj)
                    .output()
                    .unwrap();
                let error = String::from_utf8_lossy(&result.stderr);
                assert!(
                    result.status.code() == Some(1)
                        && error.contains("unsupported")
                        && error.contains(message)
                        && !obj.exists(),
                    "{target} {level} {code}: {error}"
                );
            }
        }
    }
}

/// Nothing here knows the registers of a complex number, __float128, an
/// extended long double or _Float16. A record that holds one can be declared,
/// copied and named in a prototype, but no call can pass or return it.
#[test]
fn records_with_an_unmodeled_scalar_by_value() {
    let dir = Temp::new("unmodeled");
    let src = dir.0.join("case.c");
    let obj = dir.0.join("case.o");
    let parts = [
        ("float _Complex", true),
        ("double _Complex", true),
        ("long double _Complex", true),
        ("__float128", true),
        ("_Float16", true),
        // The long double of Darwin is a double.
        ("long double", false),
    ];
    let shapes = [
        "typedef struct { P v; } R;",
        "typedef union { P v; long l; } R;",
        "typedef union { long l; P v; } R;",
        "typedef struct { P v[2]; } R;",
        "typedef struct { P v; char c[40]; } R;",
        "typedef struct { int n; struct { union { P v; } u[1]; } s; } R;",
        "typedef struct { double d; P v[]; } R;",
        "typedef struct __attribute__((packed)) { char c; P v; } R;",
    ];
    let uses = [
        "double g(R); double f(R *p) { return g(*p); }",
        "double g(double, R, ...); double f(R *p) { return g(1, *p, 2); }",
        "R g(void); void f(R *p) { *p = g(); }",
        "R g(void); void f(void) { g(); }",
        "double f(R r) { return sizeof r; }",
        "static double g(R r) { return sizeof r; } double f(R *p) { return g(*p); }",
        "R f(R *p) { return *p; }",
        "double f(double (*g)(R), R *p) { return g(*p); }",
        "R f(R (*g)(int)) { return g(1); }",
        "double g(); double f(R *p) { return g(*p); }",
        "double g(int, ...); double f(R *p) { return g(1, *p); }",
        "double f(int n, ...) { __builtin_va_list ap; __builtin_va_start(ap, n); R r = __builtin_va_arg(ap, R); return sizeof r; }",
    ];
    // What a header does with them.
    let declarations =
        "R g(R, int); double h(int, R, ...); extern R a[2], *b; typedef R (*pointer)(R);
        struct table { R (*get)(R); R r; };
        R (*address(void))(R, int) { return g; }
        void copy(R *to, const R *from) { R tmp = *from; to[1] = tmp; *to = *from; }
        unsigned long size(void) { return sizeof(R) + sizeof(g(*b, 1)); }
        R *pass(R *p, struct table *t) { t->r = p[1]; return &t->r; }";
    for target in TARGETS {
        let compile = |code: &str| {
            fs::write(&src, code).unwrap();
            let _ = fs::remove_file(&obj);
            let mut cmd = Command::new(NATIVE);
            cmd.args(["--target", target, "-O1", "-c"]).arg(&src);
            let result = cmd.arg("-o").arg(&obj).output().unwrap();
            let error = String::from_utf8_lossy(&result.stderr).into_owned();
            assert_eq!(result.status.success(), obj.exists(), "{code}: {error}");
            (result.status.code(), error)
        };
        let refused = |code: &str| {
            let (status, error) = compile(code);
            let clear = ["layout-only", "variadic"]
                .iter()
                .any(|s| error.contains(s));
            assert!(
                status == Some(1) && error.contains("unsupported") && clear,
                "{target} {code}: {error}"
            );
        };
        for (i, (part, apple)) in parts.into_iter().enumerate() {
            if !apple && target.contains("apple") {
                continue;
            }
            let heads = shapes.map(|shape| format!("#define P {part}\n{shape}\n"));
            for head in &heads {
                let (status, error) = compile(&format!("{head}{declarations}\n"));
                assert_eq!(status, Some(0), "{target} {head}: {error}");
                refused(&format!("{head}{}\n", uses[0]));
            }
            // Each use with another shape for each scalar.
            for (j, code) in uses.into_iter().enumerate() {
                refused(&format!("{}{code}\n", heads[(i + j) % heads.len()]));
            }
        }
    }
}

#[test]
fn nonlocal_returns() {
    compare(&source("resume.c"), "resume", &[&[]]);
}

#[test]
fn direct_calls_mark_the_resuming_frame() {
    let dir = Temp::new("second-return");
    let src = dir.0.join("save.c");
    let obj = dir.0.join("save.o");
    for code in [
        "int setjmp(void *); int f(void *p){return setjmp(p);}",
        "int vfork(); int f(void){return vfork();}",
        "int _setjmp(void *);\n#define SAVE _setjmp\nint f(void *p){return SAVE(p);}",
        "int again(void) __attribute__((__returns_twice__)); int f(void){return again();}",
        "int save(void*) __asm__(\"_setjmp\"); int f(void *p){return save(p);}",
        "int again(void); int f(void){return again();} int again(void) __attribute__((returns_twice));",
    ] {
        fs::write(&src, code).unwrap();
        for target in [
            "aarch64-apple-darwin",
            "aarch64-unknown-linux-gnu",
            "x86_64-unknown-linux-gnu",
        ] {
            let out = Command::new(NATIVE)
                .args(["--target", target, "--dump-ir", "-O3", "-c"])
                .arg(&src)
                .arg("-o")
                .arg(&obj)
                .output()
                .unwrap();
            let dump = String::from_utf8_lossy(&out.stderr);
            assert!(
                out.status.success() && dump.contains("has_returns_twice"),
                "{target} {code}: {dump}"
            );
        }
    }
}

#[test]
fn redeclarations_and_pack_reset() {
    compare(&source("redeclarations.c"), "redecl", &[&[]]);
}

#[test]
fn redeclared_symbols_and_strong_overrides() {
    let dir = Temp::new("symbols");
    let src = dir.0.join("symbols.c");
    let obj = dir.0.join("symbols.o");
    let other = dir.0.join("other.c");
    let exe = dir.0.join("link");
    fs::write(
        &src,
        r#"
#define WEAK __attribute__((weak))
#define HIDDEN __attribute__((visibility("hidden")))
#define PUBLIC __attribute__((visibility("default")))
extern int first_hidden HIDDEN;
int first_hidden PUBLIC;
int first_public(void) PUBLIC;
int first_public(void) HIDDEN;
int first_public(void) { return 1; }
int weak_fn(void) WEAK;
int weak_fn(void) { return 1; }
extern int weak_data WEAK;
int weak_data = 2;
int weak_data;
extern int weak_ref WEAK;
extern int weak_ref;
int weak_call(void) WEAK;
int weak_call(void);
int hidden_fn(void) HIDDEN;
int hidden_fn(void) { return 3; }
extern int hidden_data HIDDEN;
int hidden_data = 4;
extern int hidden_ref HIDDEN;
extern int hidden_ref;
int hidden_call(void) HIDDEN;
int hidden_call(void);
static int private_fn(void);
int private_fn(void) { return 5; }
static int private_data = 6;
extern int private_data;
extern int aligned_data __attribute__((aligned(64)));
int aligned_data = 7;
int late = 8;
extern int late __attribute__((aligned(64), visibility("hidden")));
int sum(void) {
    return weak_call() + weak_ref + hidden_call() + hidden_ref +
        private_fn() + private_data + hidden_fn() + hidden_data;
}
"#,
    )
    .unwrap();
    compile(NATIVE, "-O0", &[&src], &obj);

    let apple = cfg!(target_os = "macos");
    let (tool, flags) = if apple {
        ("nm", "-m")
    } else {
        ("readelf", "-Ws")
    };
    let output = Command::new(tool).arg(flags).arg(&obj).output().unwrap();
    assert!(output.status.success());
    let table = String::from_utf8(output.stdout).unwrap();
    let check = |name: &str, binding: &str, visibility: &str, undefined: bool| {
        let spelling = if apple {
            format!("_{name}")
        } else {
            name.to_owned()
        };
        let row = table
            .lines()
            .find(|line| line.split_whitespace().last() == Some(&spelling))
            .unwrap_or_else(|| panic!("missing {name}: {table}"));
        if apple {
            let scope = match (binding, visibility, undefined) {
                ("WEAK", _, _) => "weak external",
                ("LOCAL", _, _) => "non-external",
                (_, "HIDDEN", false) => "private external",
                _ => "external",
            };
            assert!(row.ends_with(&format!(" {scope} {spelling}")), "{row}");
            assert_eq!(row.contains("(undefined)"), undefined, "{row}");
        } else {
            let fields = row.split_whitespace().collect::<Vec<_>>();
            assert_eq!(&fields[4..6], &[binding, visibility], "{row}");
            assert_eq!(fields[6] == "UND", undefined, "{row}");
        }
    };
    for name in ["weak_fn", "weak_data"] {
        check(name, "WEAK", "DEFAULT", false);
    }
    for name in ["weak_call", "weak_ref"] {
        check(name, "WEAK", "DEFAULT", true);
    }
    check("first_public", "GLOBAL", "DEFAULT", false);
    for name in ["hidden_fn", "hidden_data", "late", "first_hidden"] {
        check(name, "GLOBAL", "HIDDEN", false);
    }
    for name in ["hidden_call", "hidden_ref"] {
        check(name, "GLOBAL", "HIDDEN", true);
    }
    for name in ["private_fn", "private_data"] {
        check(name, "LOCAL", "DEFAULT", false);
    }

    // Test addresses in another translation unit without alignment hints.
    fs::write(
        &other,
        r#"
int weak_fn(void) { return 42; }
int weak_data = 43;
int weak_call(void) { return 10; }
int weak_ref = 11;
int hidden_call(void) { return 12; }
int hidden_ref = 13;
int private_fn(void) { return 0; }
int private_data = 0;
extern int aligned_data, late;
int sum(void);
int main(void) {
    return sum() != 64 || weak_fn() != 42 || weak_data != 43 ||
        aligned_data != 7 || late != 8 ||
        (unsigned long)&aligned_data % 64 || (unsigned long)&late % 64;
}
"#,
    )
    .unwrap();
    compile(CC, "-O0", &[&obj, &other], &exe);
    assert_eq!(execute(&exe, &[]), (0, vec![]));
}

// Run the actual driver so a signal, timeout or partial object cannot pass
// as a diagnostic. In particular, never wait indefinitely on a regression.
fn check_limit(dir: &Temp, code: &str, message: &str) {
    let (status, err) = bounded(dir, code, message);
    assert!(
        status.code() == Some(1) && err.contains(message) && !dir.0.join("limit.o").exists(),
        "expected {message}, got {status}: {err}"
    );
}
fn bounded(dir: &Temp, code: &str, what: &str) -> (std::process::ExitStatus, String) {
    use std::time::{Duration, Instant};
    let src = dir.0.join("limit.c");
    let obj = dir.0.join("limit.o");
    let err = dir.0.join("stderr");
    let _ = fs::remove_file(&obj);
    fs::write(&src, code).unwrap();
    let mut child = Command::new(NATIVE)
        .arg("-c")
        .arg(&src)
        .arg("-o")
        .arg(&obj)
        .stderr(fs::File::create(&err).unwrap())
        .spawn()
        .unwrap();
    let start = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if start.elapsed() >= Duration::from_secs(5) {
            let _ = child.kill();
            child.wait().unwrap();
            panic!("timeout waiting for {what}");
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    (status, fs::read_to_string(err).unwrap())
}

#[test]
fn bounded_macro_expansion() {
    let dir = Temp::new("expansion");
    let budget = "macro expansion budget exceeded";
    let mut object = String::new();
    let mut function = String::from("#define F0(x) x\n");
    for i in 1..=40 {
        let j = i - 1;
        object.push_str(&format!("#define M{i} M{j} M{j}\n"));
        function.push_str(&format!("#define F{i}(x) F{j}(x) F{j}(x)\n"));
    }
    let strings = "#define STR(x) #x\n#define XSTR(x) STR(x)\n";
    for use_site in ["M40", "#if M40\n#endif", "XSTR(M40)"] {
        check_limit(
            &dir,
            &format!("{strings}#define M0 1\n{object}{use_site}\n"),
            budget,
        );
    }
    check_limit(&dir, &format!("#define M0\n{object}M40\n"), budget);
    // Individually small empty expansions must still exhaust the
    // translation unit budget when their work is reused.
    check_limit(
        &dir,
        &format!("#define M0\n{object}{}", "M14\n".repeat(20_000)),
        budget,
    );
    check_limit(&dir, &format!("{function}F40(1)\n"), budget);
    for (name, value) in [("D", "1"), ("XSTR", r#""a""#)] {
        let nested = format!(
            "{}{}{}",
            format!("{name}(").repeat(40),
            value,
            ")".repeat(40)
        );
        check_limit(
            &dir,
            &format!("{strings}#define D(x) x x\n{nested}\n"),
            budget,
        );
    }
}

#[test]
fn translation_limits_and_flat_chains() {
    let dir = Temp::new("translation");
    let src = dir.0.join("large.c");
    let out = dir.0.join("large");
    let mut code = String::from("int cases(int x){ switch(x){");
    for i in 0..2100 {
        code.push_str(&format!("case {i}:"));
    }
    code.push_str("return 3;default:return 4;}} int ladder(int x){");
    for i in 0..2100 {
        code.push_str(&format!("if(x=={i}) return {i}+7; else "));
    }
    code.push_str("return -1;} int nested(int x){");
    code.push_str(&"if(x){".repeat(127));
    code.push_str(&format!("return {}1{};", "(x+".repeat(63), ")".repeat(63)));
    code.push_str(&"}".repeat(127));
    code.push_str("return 0;}");
    code.push_str(&format!(
        "int n={}1; int sum(int x){{return {}1;}} int bits(int x){{return {}2;}}",
        "1+".repeat(8192),
        "x+".repeat(8192),
        "x|".repeat(8192)
    ));
    code.push_str(
        "int main(void){return cases(2000)!=3 || cases(-1)!=4 ||
         ladder(2099)!=2106 || ladder(2100)!=-1 || nested(1)!=64 ||
         n!=8193 || sum(2)!=16385 || bits(4)!=6;}",
    );
    fs::write(&src, code).unwrap();
    for level in LEVELS {
        compile(NATIVE, level, &[&src], &out);
        assert_eq!(execute(&out, &[]), (0, vec![]), "{level}");
    }
}

#[test]
fn shared_and_deep_record_types() {
    let dir = Temp::new("records");
    let src = dir.0.join("types.c");
    let out = dir.0.join("types.o");
    // Shared children exercise both the AAPCS64 classifier and SysV
    // merging. A union keeps the whole graph in a single eightbyte.
    let mut code = String::new();
    for (kind, tag) in [("struct", "S"), ("union", "U")] {
        code.push_str(&format!("typedef float {tag}0;"));
        for i in 0..28 {
            code.push_str(&format!(
                "typedef {kind} {{ {tag}{i} a,b; }} {tag}{};",
                i + 1
            ));
        }
        code.push_str(&format!(
            "void use{tag}({tag}28); void test{tag}({tag}28 *p){{ use{tag}(*p); }}"
        ));
    }
    fs::write(&src, code).unwrap();
    for target in ["aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu"] {
        let result = Command::new(NATIVE)
            .args(["--target", target, "-c"])
            .arg(&src)
            .arg("-o")
            .arg(&out)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
    }
    let mut deep = String::from("struct S0 { int a; };");
    for i in 0..4096 {
        deep.push_str(&format!("struct S{} {{ struct S{i} a; }};", i + 1));
    }
    check_limit(&dir, &deep, "record nesting limit exceeded");
}

#[test]
fn bounded_syntax_and_expression_trees() {
    let dir = Temp::new("nesting");
    let sum = "1+".repeat((1 << 16) - 1) + "1";
    for code in [
        format!("int f(void){{return {sum};}}"),
        format!("int n = {sum};"),
    ] {
        check_limit(&dir, &code, "expression nesting limit exceeded");
    }
    let n = 4096;
    for code in [
        format!("int x = {}1{};", "(".repeat(n), ")".repeat(n)),
        format!("int x = {}1;", "!".repeat(n)),
        format!("int f(void){{{}return 1;}}", "if (1) ".repeat(n)),
        format!("int {}x{};", "(".repeat(n), ")".repeat(n)),
        format!("int x{};", "[1]".repeat(n)),
        format!(
            "typedef int Row{}; Row x{};",
            "[1]".repeat(80),
            "[1]".repeat(80)
        ),
        format!("{}int{} x;", "typeof(".repeat(n), ")".repeat(n)),
        format!("#if {}1\n#endif\n", "!".repeat(n)),
        format!("#define A(x) x\n{}1{}\n", "A(".repeat(200), ")".repeat(200)),
    ] {
        check_limit(&dir, &code, "nesting limit exceeded");
    }
}

#[test]
#[ignore = "set SQLITE_AMALGAMATION to the extracted SQLite 3.46.1 directory"]
fn sqlite_amalgamation() {
    let dir = Temp::new("sqlite");
    let sql = PathBuf::from(std::env::var_os("SQLITE_AMALGAMATION").unwrap());
    let exe = dir.0.join("sqlite");
    let mut cmd = Command::new(NATIVE);
    if cfg!(target_os = "linux") {
        cmd.arg("-mlong-double-64");
    }
    let status = cmd
        .env("FORGE_VERIFY_EACH_PASS", "1")
        .args([
            "-O2",
            "-fsystem-headers",
            "-DSQLITE_ENABLE_FTS5",
            "-DLONGDOUBLE_TYPE=double",
            "-I",
        ])
        .arg(&sql)
        .arg(sql.join("sqlite3.c"))
        .arg(source("../../bench/sqlite.c"))
        .args(["-lm", "-o"])
        .arg(&exe)
        .status()
        .unwrap();
    assert!(status.success());
    let (rc, out) = execute(&exe, &[]);
    assert_eq!(rc, 0);
    assert!(out.starts_with(b"2069\n10000|50005000|125135575715|0|5002\n"));
    assert!(out.ends_with(b"6667|33336667\nok\n"));
}

#[test]
fn generic_and_function_designators() {
    compare(&source("generic.c"), "generic", &[&[]]);
    let dir = Temp::new("bad-generic");
    for (selector, diagnostic) in [
        ("int:1, signed int:2", "compatible types"),
        ("default:1, default:2", "duplicate default"),
        ("int:1, default:unknown", "undeclared identifier"),
        ("double:1", "no matching"),
        ("void:1", "complete object type"),
        ("struct Missing:1", "complete object type"),
        ("int[]:1", "complete object type"),
        ("int:1, int*:2, int *:3", "compatible types"),
    ] {
        check_limit(
            &dir,
            &format!("int f(void){{return _Generic(0,{selector});}}"),
            diagnostic,
        );
    }
}

#[test]
fn explicit_sections_and_declaration_order() {
    let dir = Temp::new("sections");
    let src = dir.0.join("placement.c");
    let obj = dir.0.join("placement.o");
    for target in [
        "aarch64-apple-darwin",
        "aarch64-unknown-linux-gnu",
        "x86_64-unknown-linux-gnu",
    ] {
        let apple = target.contains("apple");
        let (a, b, data) = if apple {
            ("__TEXT,__first", "__TEXT,__second", "__DATA,__value")
        } else {
            (".first", ".second", ".value")
        };
        let code = format!(
            r#"
#define AT(s) __attribute__((__section__(s)))
int fn(void) AT("{a}");
extern int value AT("{data}");
int value=9;
int fn(void);
AT("{b}") int fn(void){{return value;}}
int main(void){{return fn()!=9;}}
"#
        );
        fs::write(&src, code).unwrap();
        for level in LEVELS {
            let r = Command::new(NATIVE)
                .args(["--target", target, level, "-c"])
                .arg(&src)
                .arg("-o")
                .arg(&obj)
                .output()
                .unwrap();
            let err = String::from_utf8_lossy(&r.stderr);
            assert!(
                r.status.success() && err.contains("conflicting section"),
                "{target} {err}"
            );
            let bytes = fs::read(&obj).unwrap();
            let has = |s: &str| bytes.windows(s.len()).any(|w| w == s.as_bytes());
            assert!(has(if apple { "__second" } else { ".first" }));
            assert!(!has(if apple { "__first" } else { ".second" }));
            assert!(has(if apple { "__value" } else { ".value" }));
        }
    }
}

#[test]
fn named_section_qualifiers_and_imports() {
    use object::{Object, ObjectSection, SectionKind};
    let dir = Temp::new("section-quals");
    for target in ["aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu"] {
        let code = r#"
            #define AT(s) __attribute__((section(s)))
            const volatile int a[] AT(".fixed") = {1};
            const int b AT(".fixed") = 2;
            extern const int imported AT(".mutable");
            int c AT(".mutable") = 3;
        "#;
        let bytes = cross_object(&dir, code, target, "-O2");
        let obj = object::File::parse(&*bytes).unwrap();
        assert_eq!(
            obj.section_by_name(".fixed").unwrap().kind(),
            SectionKind::ReadOnlyData
        );
        assert_eq!(
            obj.section_by_name(".mutable").unwrap().kind(),
            SectionKind::Data
        );
    }
    let section = if cfg!(target_os = "macos") {
        "__DATA,__mixed"
    } else {
        ".mixed"
    };
    for definition in ["const volatile int a", "extern const int a"] {
        check_limit(
            &dir,
            &format!(
                r#"
                #define AT __attribute__((section("{section}")))
                {definition} AT = 1;
                int b AT = 2;
            "#
            ),
            "conflicting read-only",
        );
    }
}

#[test]
fn shared_function_prototypes_and_binary_precedence() {
    let dir = Temp::new("dag");
    let src = dir.0.join("dag.c");
    let mut code = String::new();
    for family in ["T", "U"] {
        code.push_str(&format!("typedef int {family}0(int);"));
        for i in 1..=28 {
            let prev = format!("{family}{}", i - 1);
            code.push_str(&format!("typedef {prev} *{family}{i}({prev}*,{prev}*);"));
        }
    }
    code.push_str("T28 *x; extern U28 *x; int main(int c,char **v){return 1!=");
    code.push_str(&"(1||1&&1|1^1&1==1<1<<1+1*".repeat(63));
    code.push('c');
    code.push_str(&")".repeat(63));
    code.push_str(";}");
    fs::write(&src, code).unwrap();
    let exe = dir.0.join("dag");
    compile(NATIVE, "-O3", &[&src], &exe);
    assert_eq!(execute(&exe, &[]).0, 0);
}

#[test]
fn repeated_includes_and_wide_sysv_records() {
    let dir = Temp::new("wide");
    fs::write(
        dir.0.join("large.h"),
        format!("/*{}*/", "x".repeat(1_000_000)),
    )
    .unwrap();
    check_limit(
        &dir,
        &"#include \"large.h\"\n".repeat(20_000),
        "include budget exceeded",
    );
    let mut code = String::from("typedef union {");
    for i in 0..20_000 {
        code.push_str(&format!("int x{i};"));
    }
    code.push_str("} U; U g(U);");
    for i in 0..5000 {
        code.push_str(&format!("U f{i}(U x){{return g(x);}}"));
    }
    let src = dir.0.join("wide.c");
    fs::write(&src, code).unwrap();
    let r = Command::new(NATIVE)
        .args(["--target=x86_64-unknown-linux-gnu", "-c"])
        .arg(src)
        .arg("-o")
        .arg(dir.0.join("wide.o"))
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
}

#[test]
#[cfg_attr(debug_assertions, ignore = "large control-flow stress test")]
fn large_control_flow() {
    use std::fmt::Write as _;
    let dir = Temp::new("large-cfg");
    let src = dir.0.join("cfg.c");
    let exe = dir.0.join("cfg");
    let mut code = String::from("int scatter(int x) {");
    for i in 0..10_000 {
        write!(
            code,
            "L{i}: if(x=={i}){{x=-x-1;goto L{};}}",
            (i * 7919) % 10_000
        )
        .unwrap();
    }
    code.push_str("return x;} int choose(int x){switch(x){");
    for i in 0..120_000 {
        write!(code, "case {i}:x+={};break;", i % 7).unwrap();
    }
    code.push_str("}return x;} int main(void){int i;for(i=0;i<10000;i+=127)if(scatter(i)!=-i-1)return 1;for(i=0;i<120000;i++)if(choose(i)!=i+i%7)return 2;return choose(-2)!=-2||choose(120000)!=120000;}");
    fs::write(&src, code).unwrap();
    compile(NATIVE, "-O3", &[&src], &exe);
    assert_eq!(execute(&exe, &[]).0, 0);
}

#[test]
fn pragma_and_register_constraints() {
    let dir = Temp::new("registers");
    let src = dir.0.join("registers.c");
    fs::write(
        &src,
        r#"
#define PACK(x) _Pragma(#x)
PACK(pack(push,1))
struct S { char x; int y; };
PACK(pack(pop))
int main(void) {
    int data[] = {7, 9}, i=0, j=0;
    __asm__ volatile("" : "+r"(data[i++]) : "r"(j++) : "memory");
    return data[0]!=7 || data[1]!=9 || i!=1 || j!=1 || sizeof(struct S)!=5;
}
"#,
    )
    .unwrap();
    compare(&src, "constraints", &[&[]]);
}

#[test]
fn x86_register_assembly() {
    let dir = Temp::new("x86-asm");
    let src = dir.0.join("asm.c");
    let obj = dir.0.join("asm.o");
    for (body, valid) in [
        (
            r#"unsigned a,b,c,d;
            __asm__ volatile ("cpuid" : "=a"(a),"=b"(b),"=c"(c),"=d"(d) : "a"(0),"c"(0));
            __asm__ volatile ("cmp %1, %0; cmovl %1,%0" : "+r"(a) : "r"(b) : "cc");
            __asm__ volatile ("cmp %1, %0; cmovl %1,%0" : "+r"(a) : "a"(b) : "cc");
            __asm__ volatile ("cmp %1, %0" :: "r"(a), "a"(b) : "cc");
            return a^b^c^d;"#,
            true,
        ),
        (r#"__asm__ volatile (","); return 0;"#, false),
        (r#"__asm__ volatile ("cpuid"); return 0;"#, false),
        (
            r#"int x; __asm__ volatile ("nop" : "=r"(x)); return x;"#,
            false,
        ),
    ] {
        fs::write(&src, format!("int f(void){{{body}}}")).unwrap();
        let r = Command::new(NATIVE)
            .args(["--target=x86_64-unknown-linux-gnu", "-O3", "-c"])
            .arg(&src)
            .arg("-o")
            .arg(&obj)
            .output()
            .unwrap();
        assert_eq!(
            r.status.code(),
            Some(if valid { 0 } else { 1 }),
            "{}",
            String::from_utf8_lossy(&r.stderr)
        );
    }
}

fn cross_object(dir: &Temp, code: &str, target: &str, level: &str) -> Vec<u8> {
    let src = dir.0.join("unit.c");
    let obj = dir.0.join("unit.o");
    fs::write(&src, code).unwrap();
    let r = Command::new(NATIVE)
        .env("FORGE_VERIFY_EACH_PASS", "1")
        .args(["--target", target, level, "-c"])
        .arg(&src)
        .arg("-o")
        .arg(&obj)
        .output()
        .unwrap();
    assert!(
        r.status.success(),
        "{target} {level}: {}",
        String::from_utf8_lossy(&r.stderr)
    );
    fs::read(obj).unwrap()
}

#[test]
fn bounded_always_inline_at_o0() {
    use object::{Object, ObjectSymbol};
    use std::fmt::Write;
    let dir = Temp::new("always-inline");
    let src = dir.0.join("chain.c");
    let obj = dir.0.join("chain.o");
    let exe = dir.0.join("chain");
    for (count, double) in [(20, true), (6000, false)] {
        let mut code = String::from(
            "#define F static inline __attribute__((always_inline)) int\nF helper0(int x){return x+1;}\n",
        );
        for i in 1..=count {
            let prev = i - 1;
            let expr = if double {
                format!("helper{prev}(helper{prev}(x))")
            } else {
                format!("helper{prev}(x)+1")
            };
            writeln!(code, "F helper{i}(int x){{return {expr};}}").unwrap();
        }
        let expected = if double { 1 << count } else { count + 1 };
        writeln!(
            code,
            "int main(void){{return helper{count}(0)!={expected};}}"
        )
        .unwrap();
        fs::write(&src, code).unwrap();
        compile(NATIVE, "-O0", &[&src], &obj);
        // Keep calls at the limit, but still inline the smaller helpers.
        let bytes = fs::read(&obj).unwrap();
        let file = object::File::parse(&*bytes).unwrap();
        let remaining = file
            .symbols()
            .filter(|s| {
                s.name()
                    .is_ok_and(|name| name.trim_start_matches('_').starts_with("helper"))
            })
            .count();
        assert!((1..count).contains(&remaining), "{remaining} helpers left");
        compile(CC, "-O0", &[&obj], &exe);
        assert_eq!(execute(&exe, &[]).0, 0);
    }
}

#[test]
fn local_passes_remove_dead_internal_functions_and_keep_roots() {
    use object::{Object, ObjectSymbol};
    let dir = Temp::new("local-passes");
    let src = dir.0.join("program.c");
    let exe = dir.0.join("program");
    let section = if cfg!(target_os = "macos") {
        "__TEXT,__placed"
    } else {
        ".placed"
    };
    let placement =
        format!(r#"__attribute__((section("{section}"))) int placed(void){{return 3;}}"#);
    let big = format!("int big(int x){{{}return x;}}", "if(x<1)x++;".repeat(4400));
    let resume = "int setjmp(void *); int save(void *p){return setjmp(p);}";
    for extra in ["", &placement, &big, resume] {
        let code = format!(
            r#"
            int nowhere(int);
            static int dead(int x) {{ return nowhere(x); }}
            static inline int unused(int x) {{ return dead(x); }}
            static int retained(int) __attribute__((__used__));
            static int retained(int n) {{ return n+1; }}
            static inline int __attribute__((used)) twin(int n) {{ return n+1; }}
            __attribute__((used)) static int datum = 29;
            static int helper(int n) {{ return n-3; }}
            int exported(int n) {{ return helper(n); }}
            {extra}
            int main(void) {{ return exported(3); }}
        "#
        );
        fs::write(&src, &code).unwrap();
        for level in ["-O0", "-O1", "-O2", "-O3"] {
            let bytes = cross_object(&dir, &code, "x86_64-unknown-linux-gnu", level);
            let obj = object::File::parse(&*bytes).unwrap();
            for name in ["main", "exported", "retained", "twin", "datum"] {
                assert!(
                    obj.symbol_by_name(name).is_some_and(|s| s.is_definition()),
                    "{level} {name}"
                );
            }
            for name in ["unused", "dead", "nowhere"] {
                assert!(obj.symbol_by_name(name).is_none(), "{level} {name}");
            }
            compile(NATIVE, level, &[&src], &exe);
            assert_eq!(execute(&exe, &[]).0, 0);
        }
    }
}

#[test]
fn compiler_barrier_orders_memory_without_hardware_fence() {
    use object::{Object, ObjectSection, ObjectSymbol};
    let dir = Temp::new("compiler-barrier");
    let code = r#"
        int plain(void){return 0;}
        int barrier(void){__asm__ volatile("":::"memory");return 0;}
        int reload(int *p){int old=*p; __asm__("":::"memory");return *p-old;}
        int memory(int *p){int old=*p; __asm__("" : "=m"(*p));return *p-old;}
        int folded(int *p){int old=*p; return *p-old;}
        int full(void){__sync_synchronize();return 0;}
    "#;
    for target in ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu"] {
        for level in LEVELS {
            let data = cross_object(&dir, code, target, level);
            let file = object::File::parse(&*data).unwrap();
            let body = |name: &str| {
                let sym = file.symbol_by_name(name).unwrap();
                file.section_by_index(sym.section_index().unwrap())
                    .unwrap()
                    .data_range(sym.address(), sym.size())
                    .unwrap()
                    .unwrap()
            };
            assert_eq!(body("plain"), body("barrier"), "{target} {level}");
            assert_ne!(body("plain"), body("full"), "{target} {level}");
            if level != "-O0" {
                assert_ne!(body("reload"), body("folded"), "{target} {level}");
                assert_ne!(body("memory"), body("folded"), "{target} {level}");
            }
        }
    }
}

#[test]
fn compatible_associations_and_conditional_pointers() {
    let dir = Temp::new("composite");
    let src = dir.0.join("composite.c");
    let exe = dir.0.join("composite");
    for invalid in [
        "int (*)[]:1, int (*)[5]:2",
        "int (*)():1, int (*)(double):2",
        "int (*)(int):1, int (*)(const int):2",
        "enum E {NEG=-1}*:1, int*:2",
    ] {
        check_limit(
            &dir,
            &format!("int f(void){{return _Generic(0,{invalid},default:0);}}"),
            "compatible types",
        );
    }
    check_limit(
        &dir,
        "void f(int *a,float *b){(void)(1?a:b);}",
        "incompatible pointer",
    );
    check_limit(
        &dir,
        "int f(void); int g(void){return f(1);}",
        "too many arguments",
    );
    check_limit(
        &dir,
        "int f(int); int f(); int g(void){return f();}",
        "missing function arguments",
    );
    let section = if cfg!(target_os = "macos") {
        "__DATA,__mixed"
    } else {
        ".mixed"
    };
    check_limit(
        &dir,
        &format!(
            r#"
        const int a[] __attribute__((section("{section}")))={{1}};
        int b __attribute__((section("{section}")))=2;
    "#
        ),
        "conflicting read-only",
    );
    fs::write(
        &src,
        r#"
        struct Pair {int x,y;};
        int f();
        int g();
        int main(void) {
            int (*a)[] = 0, (*b)[4]=0;
            int (*fp)()=f;
            struct Pair p={4,5};
            _Static_assert(sizeof(*(1?a:b))==4*sizeof(int),"complete right");
            _Static_assert(sizeof(*(1?b:a))==4*sizeof(int),"complete left");
            return f((char)7, 1.5f, p)!=13 || fp(7,1.5f,p)!=13 || g(1)!=42;
        }
        int f(int n, double x, struct Pair p) {return n+2*x+p.y-p.x+2;}
        int g(int n) {return n+41;}
    "#,
    )
    .unwrap();
    for level in LEVELS {
        compile(NATIVE, level, &[&src], &exe);
        assert_eq!(execute(&exe, &[]).0, 0);
    }
}

#[test]
fn nested_sysv_and_many_generic_associations() {
    use std::fmt::Write as _;
    let dir = Temp::new("nested-sysv");
    let mut code = String::from("union U {");
    for i in 0..20_000 {
        write!(code, "int x{i};").unwrap();
    }
    code.push_str("};");
    for i in 0..5000 {
        write!(
            code,
            "struct W{i}{{union U u;}}; struct W{i} f{i}(struct W{i});"
        )
        .unwrap();
    }
    code.push_str("int select(void){return _Generic((struct W19999*)0");
    for i in 0..20_000 {
        write!(code, ",struct W{i}*:{i}").unwrap();
    }
    code.push_str(");}");
    cross_object(&dir, &code, "x86_64-unknown-linux-gnu", "-O3");
}

#[test]
fn memory_builtins_and_indirect_dispatch() {
    let dir = Temp::new("mem-dispatch");
    let src = dir.0.join("dispatch.c");
    fs::write(
        &src,
        r#"
        static int f(int i) {
            static void *const first[]={&&a,&&b,&&a};
            static void *const second[]={&&b,&&a,&&c};
            static void *mutable[]={&&b,&&a};
            if(i<3) goto *first[i++];
            if(i<6) goto *second[i-3];
            mutable[0]=&&c;
            goto *mutable[i-6];
            a:return i+10;
            b:return i+20;
            c:return i+30;
        }
        int main(void){
            unsigned char buf[12]={1,2,3,4,5,6}, out[8]={0};
            int i=0, j=1, n=5;
            if(__builtin_memmove(buf+j++,buf+i++,n++)!=buf+1) return 1;
            if(i!=1||j!=2||n!=6||buf[5]!=5) return 2;
            if(__builtin_memcpy(out,buf+1,5)!=out||out[4]!=5) return 3;
            if(__builtin_memset(buf+1,0x1ff,4)!=buf+1||buf[4]!=255) return 4;
            int expected[]={11,22,13,23,14,35,36,17};
            for(i=0;i<8;i++)if(f(i)!=expected[i])return 10+i;
            return 0;
        }
    "#,
    )
    .unwrap();
    compare(&src, "dispatch-run", &[&[]]);
}

#[test]
fn modular_offsets_keep_shared_masks_and_low_carries() {
    let dir = Temp::new("modular-offsets");
    let src = dir.0.join("modular.c");
    fs::write(
        &src,
        r#"
        int printf(const char *, ...);
        typedef unsigned long long U;
        __attribute__((noinline)) U step(U x, int y, U *out) {
            U a = x & 255, b = (U)y & 127;
            U sum = a + b;
            U diff = (b - x) & 31;
            U product = (a * y) & 63;
            U sparse = ((x & 13) + y) & 13;
            *out = sum ^ (b << 7) ^ (a << 16);
            return (sum & 15) | (diff << 8) | (product << 16) | (sparse << 24);
        }
        int main(void) {
            U s = 0, out;
            for (int i = -256; i < 256; ++i) {
                for (int j = -17; j <= 17; ++j) {
                    U a = step((U)i, j, &out);
                    s = s * 31 + (a ^ out);
                }
            }
            printf("%llu\n", s);
        }
        "#,
    )
    .unwrap();
    compare(&src, "modular-run", &[&[]]);
}

#[test]
fn masked_byte_offsets_survive_writes_to_the_tagged_word() {
    let dir = Temp::new("masked-offset");
    let src = dir.0.join("scan.c");
    fs::write(
        &src,
        r#"
        int printf(const char *, ...);
        typedef unsigned long long U;
        __attribute__((noinline)) U scan(unsigned char *p, volatile U *key, unsigned char *q) {
            unsigned char *a = p + (*key & 0x00ffffffffffffffULL);
            U first = a[0];
            *key = 1;
            if (first & 1) {
                *q ^= a[1];
                return (first << 60) + a[0] + a[2];
            }
            a[1] += *q;
            return first - a[1] - a[2];
        }
        int main(void) {
            for (unsigned i = 0; i <= 21; ++i) {
                for (unsigned j = 0; j < 24; ++j) {
                    U data[] = {0, 0x0123456789abcdefULL, ~0ULL};
                    data[0] = ((U)(128 + j) << 56) | i;
                    unsigned char *p = (unsigned char *)&data;
                    U got = scan(p, data, p+j);
                    printf("%llu %llu %llu %llu\n", got, data[0], data[1], data[2]);
                }
            }
        }
        "#,
    )
    .unwrap();
    compare(&src, "masked-offset-run", &[&[]]);
}

#[test]
fn scaled_loop_addresses_keep_aliases_and_signed_indices() {
    let dir = Temp::new("loop-address");
    let src = dir.0.join("loop.c");
    fs::write(
        &src,
        r#"
        int printf(const char *, ...);
        typedef unsigned long long U;
        __attribute__((noinline)) U step(U *p, U *q, int first, int end) {
            U sum = 0;
            for (long i = first; i < end; i++) {
                U *a = p + i;
                U x = *a;
                *q += x;
                if (x & 1) a[1] ^= *a;
                else sum += a[1];
                sum += *a;
            }
            return sum;
        }
        int main(void) {
            for (int j = -4; j <= 4; ++j) {
                U a[9] = {1, ~0ull, 2, 0, 1ull << 63, 3, 5, 6, 8};
                U s = step(a+4, a+4+j, -4, 4);
                printf("%llu %llu %llu\n", s, a[4+j], a[8]);
            }
        }
        "#,
    )
    .unwrap();
    compare(&src, "loop-address-run", &[&[]]);
}

#[test]
fn delayed_address_arithmetic_keeps_preloop_reads_across_aliases() {
    let dir = Temp::new("defer-address");
    let src = dir.0.join("defer.c");
    fs::write(
        &src,
        r#"
        int printf(const char *, ...);
        typedef unsigned long long U;
        __attribute__((noinline)) U probe(U *base, U *out, int offset, unsigned n) {
            U a = *base;
            U index = (U)offset;
            U end = a + index, x = a ^ index;
            for (unsigned i = 0; i < n; ++i) {
                *out += i;
                x += *base ^ i;
            }
            if (x & 1) return end + x;
            return end - x;
        }
        int main(void) {
            for (int j = -17; j <= 17; ++j) for (unsigned n = 0; n < 8; ++n) {
                U a = ~0ull, b = 1ull << 63;
                U x = probe(&a, &b, j, n);
                U y = probe(&a, &a, j, n);
                printf("%llu %llu %llu %llu\n", x, y, a, b);
            }
        }
        "#,
    )
    .unwrap();
    compare(&src, "defer-run", &[&[]]);
}

#[test]
fn zero_and_range_checks_leave_local_results_and_volatile_reads_in_order() {
    let dir = Temp::new("zero-range");
    let src = dir.0.join("range.c");
    fs::write(
        &src,
        r#"
        int printf(const char *, ...);
        typedef unsigned long long U;
        __attribute__((noinline)) U fill(U x, U *p) {
            *p = x * 17 + 3;
            return x;
        }
        __attribute__((noinline)) U pick(U x) {
            U a;
            U n = fill(x, &a);
            if (!n) return 7;
            U old = a;
            if (n < 4) return 7;
            return old;
        }
        __attribute__((noinline)) U filter(U x, volatile U *q) {
            U a, b;
            U n = fill(x, &a);
            if (!n) return 7;
            b = a;
            U old = *q;
            if (n < 4) return 7;
            *q = n;
            return old ^ b;
        }
        int main(void) {
            U data[] = {0, 1, 2, 3, 4, 5, 1ull << 63, ~0ull};
            volatile U state = 42;
            for (int i = 0; i < 8; ++i) {
                U r = filter(data[i], &state) + pick(data[i]);
                printf("%llu %llu\n", r, state);
            }
        }
        "#,
    )
    .unwrap();
    compare(&src, "range-run", &[&[]]);
}

#[test]
fn mask_loops_keep_the_current_element_at_early_exits() {
    let dir = Temp::new("mask-live");
    let src = dir.0.join("scan.c");
    fs::write(
        &src,
        r#"
        int printf(const char *, ...);
        typedef unsigned long long U;
        __attribute__((noinline)) U scan(U mask, unsigned stop, volatile U *out) {
            unsigned n = 0;
            U a = 1;
            while (mask) {
                if (n == stop || n >= 64) break;
                a = (a ^ mask) + n;
                out[n++] = a;
                mask &= mask - 1;
            }
            return (mask - a) ^ n;
        }
        int main(void) {
            U masks[] = {0, 1, 2, 0x11, 0x5555555555555555ull, 1ull << 63, ~0ull};
            for (int i = 0; i < 7; ++i) for (unsigned j = 0; j <= 65; ++j) {
                volatile U a[64] = {0};
                U r = scan(masks[i], j, a);
                for (int k = 0; k < 64; ++k) r = 17 * r + a[k];
                printf("%llu\n", r);
            }
        }
        "#,
    )
    .unwrap();
    compare(&src, "scan-run", &[&[]]);
}

#[test]
fn early_loop_exits_keep_their_own_values_and_store_order() {
    let dir = Temp::new("loop-exit");
    let src = dir.0.join("exit.c");
    fs::write(
        &src,
        r#"
        int printf(const char *, ...);
        typedef unsigned long long U;
        __attribute__((noinline)) U step(unsigned stop, U x, U *p, U *q) {
            for (unsigned i = 0; i < 7; ++i) {
                *p += x;
                if (i == stop) return *q ^ i;
                x = (x << 1) ^ *q;
                *q = x;
            }
            return *p + 7;
        }
        int main(void) {
            for (unsigned i = 0; i <= 8; ++i) {
                U a = ~0ull, b = 1ull << 63;
                U x = step(i, i, &a, &b);
                U y = step(i, b, &a, &a);
                printf("%llu %llu %llu %llu\n", x, y, a, b);
            }
        }
        "#,
    )
    .unwrap();
    compare(&src, "exit-run", &[&[]]);
}

#[test]
fn nested_calls_preserve_aliased_local_updates_and_wrapping_results() {
    let dir = Temp::new("nested-slot");
    let src = dir.0.join("nested.c");
    fs::write(
        &src,
        r#"
        int printf(const char *, ...);
        typedef unsigned long long U;
        static U update(U *state, U *out, U x) {
            U a = *state, y = a ^ x;
            #define STEP y = y * x + a;
            #define FIVE STEP STEP STEP STEP STEP
            FIVE FIVE FIVE FIVE FIVE FIVE FIVE FIVE
            *state = y;
            *out += x;
            return *state;
        }
        __attribute__((noinline)) U fold(U seed, unsigned n, U *out) {
            U a = seed, v = 0;
            for (unsigned i = 0; i < n; ++i)
                for (unsigned j = 0; j < n; ++j)
                    v ^= update(&a, (i ^ j) & 1 ? out : &a, i + 3ull * j);
            return v ^ a;
        }
        int main(void) {
            for (unsigned n = 0; n < 16; ++n) {
                U out = n;
                U x = fold(~(U)n, n, &out);
                U y = update(&out, &x, n);
                printf("%llu %llu %llu\n", x, y, out);
            }
        }
        "#,
    )
    .unwrap();
    compare(&src, "nested-run", &[&[]]);
}

#[test]
fn loop_tests_preserve_counter_values_across_aliased_writes() {
    let dir = Temp::new("loop-tests");
    let src = dir.0.join("step.c");
    fs::write(
        &src,
        r#"
        int printf(const char *, ...);
        typedef unsigned long long U;
        __attribute__((noinline)) U step(volatile U *p, volatile U *q, U x, unsigned n) {
            for (; n; --n) {
                int last = n == 1;
                int negative = (long long)x < -1;
                if (*p & 4) *q = x + *p;
                else *p += x ^ n;
                U saved = *q;
                if (negative) *p = saved ^ x;
                if (last) *q = saved + 77;
                else *p += saved * 7;
                x = (x ^ *p) + *q + n;
            }
            return x;
        }
        int main(void) {
            U edge[] = {0, 1, 1ULL<<63, (1ULL<<63)-1, ~1ULL, ~0ULL};
            for (unsigned i=0; i<6; ++i) for (unsigned n=0; n<17; ++n) {
                U a = edge[i], b = n + 4;
                U x = step(&a, &b, a, n);
                U y = step(&b, &b, x, n);
                printf("%llu %llu %llu %llu\n", a, b, x, y);
            }
        }
        "#,
    )
    .unwrap();
    compare(&src, "loop-test-output", &[&[]]);
}

#[test]
fn repeated_byte_reductions_observe_intervening_writes() {
    let dir = Temp::new("repeated-byte");
    let src = dir.0.join("scan.c");
    fs::write(
        &src,
        r#"
        typedef unsigned long long U;
        int printf(const char *, ...);
        __attribute__((noinline)) void edit(signed char *q) { *q = -72; }
        __attribute__((noinline)) U scan(const signed char *p, signed char *q, U n,
                                        U *count, U seed, U change) {
            U acc = seed;
            for (U row = 0; row < *count; ++row) {
                if (row == change) edit(q);
                if (row == 6) *q = 119;
                U h = acc + row;
                U i = 0;
                if (i < n) do { h = h * 33 + p[i++]; } while (i < n);
                acc ^= h;
            }
            return acc;
        }
        int main(void) {
            signed char data[65], other = 0;
            for (U n = 0; n <= 65; ++n) {
                for (U i = 0; i < 65; ++i) data[i] = (signed char)(i*67 - 127);
                for (U rows = 0; rows < 13; ++rows) {
                    const signed char *p = n && rows ? data : 0;
                    U a = scan(p, data, n, &rows, ~0ULL, 2);
                    U b = scan(p, &other, n, &rows, 1ULL << 63, 3);
                    U c = scan(p, data + n/2, n, &rows, a + b, 5);
                    printf("%llu %llu %llu %d %d\n", a, b, c, data[0], other);
                }
            }
        }
        "#,
    )
    .unwrap();
    compare(&src, "repeated-input", &[&[]]);
}

#[test]
fn nested_table_lookups_preserve_wrapping_steps_and_aliased_bytes() {
    let dir = Temp::new("table-lookup");
    let src = dir.0.join("table.c");
    fs::write(
        &src,
        r#"
        typedef unsigned long long U;
        int printf(const char *, ...);
        __attribute__((noinline)) U fold(const unsigned char *p, const U *tab, int n, U acc) {
            U sum = 0;
            while (n >= 8) {
                for (int j = 1; j <= 8; ++j) {
                    U word = tab[p[n-j]];
                    acc = (acc >> (word & 63)) ^ word;
                    sum += word;
                }
                n -= 8;
            }
            return (sum * 17) ^ acc;
        }
        int main(void) {
            U table[256];
            unsigned char data[64];
            for (int i = 0; i < 256; ++i) table[i] = i * 0x9e3779b97f4a7c15ULL;
            for (int i = 0; i < 64; ++i) data[i] = (unsigned char)(255 - 63*i);
            for (int n = -1; n <= 64; ++n) {
                U a = fold(data, table, n, ~0ULL);
                U b = fold((const unsigned char *)table, table, n, 1ULL << 63);
                printf("%llu %llu\n", a, b);
            }
        }
        "#,
    )
    .unwrap();
    compare(&src, "table-run", &[&[]]);
}

#[test]
fn guarded_signed_indexes_keep_aliases_and_volatile_order() {
    let dir = Temp::new("index-bounds");
    let src = dir.0.join("offsets.c");
    fs::write(
        &src,
        r#"
        int printf(const char *, ...);
        typedef unsigned char byte;
        __attribute__((noinline)) unsigned left(volatile byte *p, volatile byte *q, int i) {
            if (i <= 0) return 7;
            byte a = p[i-1];
            q[i-2] = (byte)(13*a + 3);
            byte b = p[i-3];
            p[i-4] = (byte)(a ^ b);
            return (a << 16) | (b << 8) | q[i-5];
        }
        __attribute__((noinline)) unsigned right(volatile byte *p, volatile byte *q, int i) {
            if (i > 0) return 9;
            byte a = p[i+1];
            q[i+2] = (byte)(5*a + 1);
            byte b = p[i+3];
            p[i+4] = (byte)(a + b);
            return (a << 16) | (b << 8) | q[i+5];
        }
        int main(void) {
            byte buf[96];
            for (int k = 0; k < 96; ++k) buf[k] = (byte)(31*k+97);
            for (int d = -5; d <= 5; ++d) for (int i = -32; i <= 32; ++i) {
                byte *p = buf+48, *q = p+d;
                unsigned x = left(p,q,i), y = right(p,q,i);
                printf("%u %u %u\n", x, y, (unsigned)p[i]);
            }
            printf("%u %u\n", left(0,0,-2147483647-1), right(0,0,2147483647));
        }
        "#,
    )
    .unwrap();
    compare(&src, "offsets-run", &[&[]]);
}

#[test]
fn clamped_sign_preserves_other_paths_and_signed_boundaries() {
    let dir = Temp::new("clamped-sign");
    let src = dir.0.join("clamp.c");
    fs::write(
        &src,
        r#"
        int printf(const char *, ...);
        __attribute__((noinline)) int less(long long d, int other, volatile int *seen) {
            int n;
            if (other) n = other;
            else {
                if (d > 2147483647LL) return 0;
                if (d < -2147483648LL) return 1;
                n = (int)d;
            }
            *seen += n < 0;
            return n < 0;
        }
        __attribute__((noinline)) int sign(int d, int other) {
            signed char n;
            if (other) n = (signed char)other;
            else {
                if (d > 127) return 0;
                if (d < -128) return 1;
                n = (signed char)d;
            }
            return n < 0;
        }
        int main(void) {
            long long v[] = {-9223372036854775807LL-1, -2147483649LL, -2147483648LL,
                -129, -128, -1, 0, 1, 127, 128, 2147483647LL, 2147483648LL, 9223372036854775807LL};
            for (int i = 0; i < 13; ++i) for (int j = -1; j <= 1; ++j) {
                volatile int seen = 0;
                int r = less(v[i], j, &seen);
                printf("%d %d %d\n", r, seen, sign((int)v[i], j));
            }
        }
        "#,
    )
    .unwrap();
    compare(&src, "clamped-results", &[&[]]);
}

#[test]
fn narrow_loaded_updates_observe_aliases_and_volatile_memory() {
    let dir = Temp::new("narrow-load");
    let src = dir.0.join("update.c");
    fs::write(
        &src,
        r#"
        int printf(const char *, ...);
        __attribute__((noinline)) void update(unsigned char *p, unsigned char *q) {
            unsigned x = *p;
            *q = 31;
            *p = (unsigned char)(x & 0xfffffff9u);
            p[1] = (unsigned char)(4294967323ull - (signed char)p[1]);
            p[2] ^= 0x123456a5u;
        }
        __attribute__((noinline)) void word(volatile unsigned short *p, volatile unsigned short *q) {
            unsigned x = *p;
            *q = 0x8765;
            *p = (unsigned short)(x + 0xfff0u);
            p[1] |= 0x8001u;
        }
        int main(void) {
            for (unsigned i = 0; i < 256; ++i) for (int j = 0; j < 2; ++j) {
                unsigned char b[] = {99, i, 255-i, i, 71};
                volatile unsigned short w[] = {41, i*257, i, 23};
                update(b+1, b+1+j);
                word(w+1, w+1+j);
                for (int k = 0; k < 5; ++k) printf("%d ", b[k]);
                for (int k = 0; k < 4; ++k) printf("%d ", w[k]);
                printf("\n");
            }
        }
        "#,
    )
    .unwrap();
    compare(&src, "narrow-updates", &[&[]]);
}

#[test]
fn shifted_join_sums_keep_signed_and_wrapping_inputs() {
    let dir = Temp::new("shifted-join");
    let src = dir.0.join("sum.c");
    fs::write(
        &src,
        r#"
        int printf(const char *, ...);
        typedef unsigned long long U;
        __attribute__((noinline)) U encode(const unsigned short *p, const unsigned *q, unsigned n, U start) {
            U a = p[0], b = start, r = 0;
            for (unsigned i = 0; i < n; ++i) {
                r = 31 * r + (unsigned)(((long long)a + q[i]) >> 16);
                r = 31 * r + (unsigned)((b + q[i]) >> 16);
                r = 31 * r + (unsigned char)(((int)(short)a + p[i]) >> 1);
                a = p[i];
                b = i & 1 ? p[i] : start;
            }
            return r;
        }
        int main(void) {
            unsigned short p[] = {0, 1, 32767, 32768, 65535, 7};
            unsigned q[] = {0, ~0u, 1, 65535, 0x7fffffffu, 0x80000000u};
            U starts[] = {0, 1, ~0u, ~0ull, 1ull << 63};
            for (int i = 0; i < 5; ++i) for (int n = 0; n <= 6; ++n)
                printf("%llu\n", encode(p, q, n, starts[i]));
        }
        "#,
    )
    .unwrap();
    compare(&src, "join-values", &[&[]]);
}

#[test]
fn guarded_switches_preserve_defaults_and_side_entrances() {
    let dir = Temp::new("guarded-switch");
    let src = dir.0.join("guard.c");
    fs::write(
        &src,
        r#"
        int printf(const char *, ...);
        __attribute__((noinline)) int route(unsigned char key, int fallback, volatile int *p) {
            if (key == 255) {
                if (*p) *p += 2;
                switch (key) {
                    case 0: return -5;
                    case 255: return *p + 17;
                    default: return -9;
                }
            }
            if ((signed char)key != -7 && !fallback) return -1;
            *p += 1;
            switch (key) {
                case 0: return *p;
                case 2: return *p + 1;
                case 127: return *p + 2;
                case 249: return *p + 3;
                default: return *p + 9;
            }
        }
        int main(void) {
            for (int i = 0; i < 256; ++i) for (int j = 0; j < 4; ++j) {
                volatile int p = j;
                int r = route(i, j & 1, &p);
                printf("%d %d\n", r, p);
            }
        }
        "#,
    )
    .unwrap();
    compare(&src, "guarded-route", &[&[]]);
}

#[test]
fn selected_differences_wrap_at_the_original_width() {
    let dir = Temp::new("selected-difference");
    let src = dir.0.join("select.c");
    fs::write(
        &src,
        r#"
        int printf(const char *, ...);
        typedef unsigned long long U;
        __attribute__((noinline)) U span(U x, U y, U k, int g) {
            U a = x - y;
            U b = k < a ? x - k : y;
            return (x - (g ? y : b)) ^ a;
        }
        __attribute__((noinline)) unsigned part(unsigned x, unsigned y, unsigned k, int g) {
            unsigned a = x - y;
            unsigned b = (int)k < (int)a ? y : x - k;
            return (x - (g ? b : y)) ^ a;
        }
        int main(void) {
            U v[] = {0, 1, 0x7fffffffu, 0x80000000u, ~0u, (1ull << 63) - 1, 1ull << 63, ~0ull};
            for (int i = 0; i < 8; ++i) for (int j = 0; j < 8; ++j)
                for (int k = 0; k < 8; ++k) for (int g = -1; g <= 1; ++g)
                    printf("%llu %u\n", span(v[i], v[j], v[k], g), part(v[i], v[j], v[k], g));
        }
        "#,
    )
    .unwrap();
    compare(&src, "selected-span", &[&[]]);
}

#[test]
fn narrowed_offset_counts_preserve_high_bits_and_signed_deltas() {
    let dir = Temp::new("narrow-count");
    let src = dir.0.join("count.c");
    fs::write(
        &src,
        r#"
        int printf(const char *, ...);
        typedef unsigned long long U;
        __attribute__((noinline)) U counts(unsigned x, signed char y, U *shared) {
            unsigned n = (unsigned)(64ull - x - (U)y);
            unsigned m = 128u - x;
            *shared = 4294967360ull - x - (U)y;
            return (0x123456789abcdef0ull >> (n & 63)) ^ (m & 63) ^
                   ((64u - x) & 129) ^ ((65u - x) & 63) ^ (*shared >> 32);
        }
        int main(void) {
            unsigned xs[] = {0, 1, 63, 64, 127, 128, 0x7fffffff, 0x80000000u, ~0u};
            for (int i = 0; i < 9; ++i) for (int j = -128; j <= 127; ++j) {
                U out;
                U value = counts(xs[i], (signed char)j, &out);
                printf("%llu %llu\n", value, out);
            }
        }
        "#,
    )
    .unwrap();
    compare(&src, "count-run", &[&[]]);
}

#[test]
fn wrapping_offsets_in_shift_counts_and_shared_sums() {
    let dir = Temp::new("offset-sub");
    let src = dir.0.join("offset.c");
    fs::write(
        &src,
        r#"
        int printf(const char *, ...);
        typedef unsigned long long U;
        __attribute__((noinline)) U fold(U x, unsigned y, U *p) {
            U a = 3ull - (x + 65ull);
            unsigned b = 64u - (y + 8u);
            U c = x + 17ull;
            *p = 5ull - c;
            return (a >> (b & 63)) ^ c ^ b;
        }
        int main(void) {
            U data[] = { 0, 1, 55, 56, 64, 255, 0x7fffffffull, 0xffffffffull,
                         1ull << 63, ~0ull - 64, ~0ull };
            for (int i = 0; i < 11; ++i) for (int j = 0; j < 11; ++j) {
                U out;
                U result = fold(data[i], (unsigned)data[j], &out);
                printf("%llu %llu\n", result, out);
            }
        }
        "#,
    )
    .unwrap();
    compare(&src, "offset-run", &[&[]]);
}

#[test]
fn nested_multi_entry_cycles_keep_each_incoming_value() {
    let dir = Temp::new("multi-entry");
    let src = dir.0.join("cycles.c");
    fs::write(
        &src,
        r#"
        int printf(const char *, ...);
        __attribute__((noinline)) unsigned walk(unsigned n, unsigned x, unsigned seed) {
            for (unsigned j = 0; j < 5; ++j) {
                unsigned i = n;
                if (!i) continue;
                if ((j ^ x) & 1) goto odd;
                even:
                    seed = seed * 31 + i;
                    if (--i == 0) continue;
                odd:
                    seed = (seed << 3) ^ i;
                    if (--i) goto even;
            }
            return seed;
        }
        int main(void) {
            for (unsigned n = 0; n <= 24; ++n)
                printf("%u %u\n", walk(n, 0, ~n), walk(n, 1, n));
        }
        "#,
    )
    .unwrap();
    compare(&src, "cycles-run", &[&[]]);
}

#[test]
fn unlikely_paths_keep_aliases_and_exit_values() {
    let dir = Temp::new("loop-sides");
    let src = dir.0.join("sides.c");
    fs::write(
        &src,
        r#"
        int printf(const char *, ...);
        static __attribute__((noinline)) unsigned walk(unsigned *p, unsigned *q, unsigned n) {
            unsigned x = 0x80000000u;
            for (unsigned i = 0; i < n; ++i) {
                if (__builtin_expect((*p & 3u) == 1u, 0)) {
                    *q += i + x;
                    if (*p == 0) return i;
                } else {
                    x ^= *q;
                    *p += 3u;
                }
                if (__builtin_expect((int)x < 0, 1)) *q ^= i;
                else if (x != i) x += *p;
                x += i + *q;
            }
            return x;
        }
        int main(void) {
            for (unsigned k = 0; k < 64; ++k) {
                unsigned a = k, b = 0xffffffffu - k;
                unsigned x = walk(&a, k & 2u ? &a : &b, k);
                printf("%u %u %u\n", x, a, b);
            }
            return 0;
        }
        "#,
    )
    .unwrap();
    compare(&src, "loop-sides-run", &[&[]]);
}

#[test]
fn nested_latches_keep_calls_on_their_original_paths() {
    let dir = Temp::new("loop-calls");
    let src = dir.0.join("loops.c");
    fs::write(
        &src,
        r#"
        int printf(const char *, ...);
        static volatile unsigned calls;
        static __attribute__((noinline)) unsigned mix(unsigned *p, unsigned x) {
            ++calls;
            *p = *p * 33u + x;
            return *p ^ (x >> 7);
        }
        static __attribute__((noinline)) unsigned walk(unsigned n, unsigned *a, unsigned *b) {
            unsigned x = ~n;
            for (unsigned i = 0; i < n; ++i) {
                if (x & 1u) {
                    x += *a;
                    continue;
                }
                unsigned j = 0;
                do {
                    x += *b ^ i;
                    if (x & 4u) x ^= mix(a, j);
                } while (++j < (i & 7u));
                if (x & 2u) x += mix(b, i);
                for (j = 0; j < (x & 3u); ++j) *b += x ^ j;
            }
            return x;
        }
        int main(void) {
            for (unsigned n = 0; n < 128; ++n) {
                unsigned a = n | 1u, b = 0x80000000u + n;
                unsigned x = walk(n, &a, n & 1u ? &a : &b);
                printf("%u %u %u %u\n", x, a, b, calls);
            }
            return 0;
        }
        "#,
    )
    .unwrap();
    compare(&src, "loop-calls-run", &[&[]]);
}

#[test]
fn nested_dispatch_keeps_aliased_calls_in_the_loop() {
    let dir = Temp::new("loop-dispatch");
    let src = dir.0.join("dispatch.c");
    let mut code = String::from("int printf(const char *, ...); typedef unsigned U;\n");
    for k in 1..=9 {
        code.push_str(&format!(
            "static __attribute__((noinline)) U step{k}(U *a, U *b, U i) {{\n\
             *a = (*a + {k}u) ^ i; *b -= *a; return *b ^ (i + {k}u); }}\n"
        ));
    }
    code.push_str(
        r#"
        static __attribute__((noinline)) U run(unsigned char x, int y, U n, U *a, U *b) {
            U sum = 0;
            while (n) {
                U delta;
                ++*b;
                switch (x) {
        "#,
    );
    for (i, label) in ["case 0", "case 255", "default"].iter().enumerate() {
        code.push_str(&format!("{label}: switch (y) {{\n"));
        for (j, inner) in ["case -1", "case 128", "default"].iter().enumerate() {
            let k = 3 * i + j + 1;
            code.push_str(&format!("{inner}: delta = step{k}(a, b, n); break;\n"));
        }
        code.push_str("} break;\n");
    }
    code.push_str(
        r#"
                }
                sum += delta + *a;
                --n;
            }
            return sum;
        }
        int main(void) {
            int keys[] = { -1, 0, 1, 128, 255, 256 };
            for (int i = 0; i < 6; ++i) for (int j = 0; j < 6; ++j)
                for (U n = 0; n <= 6; ++n) {
                    U a = ~n, b = 2;
                    U s = run(keys[i], keys[j], n, &a, &b);
                    U t = run(keys[i], keys[j], n, &a, &a);
                    printf("%u %u %u %u\n", s, t, a, b);
                }
        }
        "#,
    );
    fs::write(&src, code).unwrap();
    compare(&src, "loop-dispatch-run", &[&[]]);
}

#[test]
fn guarded_byte_comparison_respects_empty_prefixes_and_unsigned_order() {
    let dir = Temp::new("guarded-prefix");
    let src = dir.0.join("prefix.c");
    fs::write(
        &src,
        r#"
        int printf(const char *, ...);
        int memcmp(const void *, const void *, __SIZE_TYPE__);
        typedef unsigned char byte;
        __attribute__((noinline)) int compare(const byte *a, const byte *b,
                                               __SIZE_TYPE__ n, __SIZE_TYPE__ m) {
            __SIZE_TYPE__ len = n < m ? n : m;
            if (len) {
                int d = memcmp(a, b, len);
                if (d) return d < 0 ? -1 : 1;
            }
            return (n > m) - (n < m);
        }
        int main(void) {
            const byte x[] = {0, 127, 128, 255, 0, 128, 127, 0};
            for (int i = 0; i < 5; ++i) for (int j = 0; j < 5; ++j)
                for (int n = 0; n <= 4; ++n) for (int m = 0; m <= 4; ++m)
                    printf("%d\n", compare(n ? x + i : 0, m ? x + j : 0, n, m));
        }
        "#,
    )
    .unwrap();
    compare(&src, "prefix-run", &[&[]]);
}

#[test]
fn prefix_ordering_preserves_private_and_shared_sign_tests() {
    let dir = Temp::new("prefix-order");
    let src = dir.0.join("order.c");
    fs::write(
        &src,
        r#"
        typedef __SIZE_TYPE__ U;
        int printf(const char *, ...);
        int memcmp(const void *, const void *, U);
        __attribute__((noinline)) int before(const unsigned char *x, const unsigned char *y,
                                             U n, U m, volatile int *seen) {
            U k = n < m ? n : m;
            if (k) {
                int d = memcmp(x, y, k);
                if (d) {
                    if (d < 0) { *seen += 3; return 1; }
                    *seen += 7;
                    return 0;
                }
            }
            return n < m;
        }
        __attribute__((noinline)) int shared(const unsigned char *x, const unsigned char *y,
                                             U n, U m, volatile int *seen) {
            U k = n < m ? n : m;
            if (!k) return 0;
            int d = memcmp(x, y, k);
            if (!d) return 2;
            if (0 < d) { *seen += 11; return 3; }
            *seen += d < 0;
            return 4;
        }
        int main(void) {
            const unsigned char data[] = {255,128,255,127,0,128,1,1,0,1,255,255};
            volatile int seen = 0;
            for (int i = 0; i < 7; ++i) for (int j = 0; j < 7; ++j)
                for (U n = 0; n <= 6; ++n) for (U m = 0; m <= 6; ++m) {
                    const unsigned char *x = n ? data+i : 0, *y = m ? data+j : 0;
                    int a = before(x, y, n, m, &seen);
                    int b = shared(x, y, n, m, &seen);
                    printf("%d %d %d\n", a, b, seen);
                }
        }
        "#,
    )
    .unwrap();
    compare(&src, "prefix-order-run", &[&[]]);
}

#[test]
fn three_way_comparisons_keep_equal_arguments_and_conditional_stores() {
    let dir = Temp::new("order-arms");
    let src = dir.0.join("order.c");
    fs::write(
        &src,
        r#"
        int printf(const char *, ...);
        typedef unsigned long long U;
        __attribute__((noinline)) U pair(long long a, long long b, U *x, U *y) {
            U lo = *x, hi = *y, n = (U)a;
            if (a < b) lo = n + 1;
            else if (a > b) hi = n - 1;
            else return lo + 3 * hi;
            if (lo < hi) *x = lo;
            else if (lo > hi) *y = hi;
            else return lo;
            return *x + *y + (lo ^ hi);
        }
        int main(void) {
            long long k[] = { -9223372036854775807LL - 1, -2, -1, 0, 1, 2, 9223372036854775807LL };
            for (int i = 0; i < 7; ++i) for (int j = 0; j < 7; ++j) {
                U x = (U)k[j], y = ~x;
                U p = pair(k[i], k[j], &x, &y);
                U q = pair(k[i], k[j], &x, &x);
                printf("%llu %llu %llu %llu\n", p, q, x, y);
            }
        }
        "#,
    )
    .unwrap();
    compare(&src, "order-run", &[&[]]);
}

#[test]
fn wide_dispatch_keeps_loop_state_across_calls_and_spills() {
    let dir = Temp::new("dispatch-state");
    let src = dir.0.join("state.c");
    let mut code = String::from(
        r#"
        int printf(const char *, ...);
        typedef unsigned long long U;
        __attribute__((noinline)) U step(volatile U *p, U n, U x) {
            *p += n;
            return x ^ *p;
        }
        __attribute__((noinline)) U run(const signed char *s, U *a, U *b, U n) {
            U x = *a, y = *b, z = n, w = ~n;
            for (int i = 0; i < 512; ++i) {
                ++n;
                switch (s[i]) {
        "#,
    );
    for k in -24..24 {
        let p = if k < 0 { "a" } else { "b" };
        code.push_str(&format!(
            "case {k}: x = step({p}, y + {k}, x * {m}u); z ^= x + {k}; break;\n",
            m = 2 * k + 49,
        ));
    }
    code.push_str(
        r#"
                default: w += *a ^ *b; break;
                }
                y += z ^ w;
                w = (w << 5) | (w >> 59);
            }
            return (n ^ x) + (y ^ z) + w;
        }
        int main(void) {
            signed char bytes[512];
            for (int i = 0; i < 512; ++i) bytes[i] = (i * 13 % 53) - 26;
            U a = 1, b = 3;
            U r = run(bytes, &a, &b, ~99ull);
            U t = run(bytes, &a, &a, r);
            printf("%llu %llu %llu %llu\n", r, t, a, b);
        }
        "#,
    );
    fs::write(&src, code).unwrap();
    compare(&src, "dispatch-state-run", &[&[]]);
}

/// The compiler gets limits: copies of a dispatch that go on with each other
/// were made until the memory was used up.
#[test]
fn dispatch_behind_a_test_that_repeats() {
    let dir = Temp::new("dispatch-repeat");
    for target in [
        "x86_64-unknown-linux-gnu",
        "aarch64-unknown-linux-gnu",
        "aarch64-apple-darwin",
    ] {
        for level in ["-O0", "-O1", "-O2", "-O3"] {
            let obj = dir.0.join("unit.o");
            let r = Command::new("sh")
                .args([
                    "-c",
                    "ulimit -t 20; ulimit -v 4194304 2>/dev/null; exec \"$@\"",
                    "sh",
                    NATIVE,
                ])
                .args(["--target", target, level, "-c"])
                .arg(source("dispatch.c"))
                .arg("-o")
                .arg(&obj)
                .output()
                .unwrap();
            assert!(
                r.status.success(),
                "{target} {level}: {}\n{}",
                r.status,
                String::from_utf8_lossy(&r.stderr)
            );
            assert!(
                fs::metadata(&obj).unwrap().len() < 32 << 10,
                "{target} {level}"
            );
        }
    }
    compare(&source("dispatch.c"), "dispatch-repeat-run", &[&[]]);
}

#[test]
fn scopes_jumps_rotations_and_constants() {
    compare(&source("scopes.c"), "scopes", &[&[]]);
}

#[test]
fn feature_queries_prefetches_and_library_calls() {
    compare(&source("features.c"), "features", &[&[]]);
}

#[test]
fn forms_that_feature_queries_announce() {
    use object::{Object, ObjectSection, ObjectSymbol, SymbolFlags, elf};
    compare(&source("guarded.c"), "guarded", &[&[]]);
    let dir = Temp::new("guarded-object");
    let code = r#"
        #define PROTECTED __attribute__((visibility("protected")))
        void early(void) __attribute__((constructor(7), aligned(128)));
        void early(void) {}
        __attribute__((constructor)) static void late(void) {}
        PROTECTED int data = 1;
        PROTECTED int defined(void) { return data; }
        int other(void) PROTECTED;
        extern int elsewhere PROTECTED;
        int name(void) __attribute__((alias("defined"))) PROTECTED;
        __attribute__((weak)) PROTECTED int replaced(void) { return other() + elsewhere; }
        int plain(void) { return 2; }
    "#;
    for target in ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu"] {
        for level in ["-O0", "-O1", "-O2", "-O3"] {
            let bytes = object_with(&dir, code, target, &[level]);
            let file = object::File::parse(&*bytes).unwrap();
            let symbol = |name: &str| file.symbols().find(|s| s.name() == Ok(name)).unwrap();
            for (name, want) in [
                ("data", elf::STV_PROTECTED),
                ("defined", elf::STV_PROTECTED),
                ("other", elf::STV_PROTECTED),
                ("elsewhere", elf::STV_PROTECTED),
                ("name", elf::STV_PROTECTED),
                ("replaced", elf::STV_PROTECTED),
                ("plain", elf::STV_DEFAULT),
            ] {
                let SymbolFlags::Elf { st_other, .. } = symbol(name).flags() else {
                    unreachable!()
                };
                assert_eq!(st_other & 3, want, "{target} {level} {name}");
            }
            assert_eq!(symbol("early").address() % 128, 0, "{target} {level}");
            let text = symbol("early").section_index().unwrap();
            assert!(file.section_by_index(text).unwrap().align() >= 128);
            for name in [".init_array", ".init_array.00007"] {
                let section = file.section_by_name(name).unwrap();
                assert_eq!(section.size(), 8, "{target} {level} {name}");
            }
        }
    }
    for (code, message) in [
        (
            "__attribute__((constructor(65536))) void f(void) {}",
            "constructor priority not in 0 to 65535",
        ),
        (
            "__attribute__((constructor(-1))) void f(void) {}",
            "constructor priority not in 0 to 65535",
        ),
        (
            "__attribute__((visibility(\"public\"))) void f(void) {}",
            "unsupported visibility 'public'",
        ),
        (
            "void *f(void *p) { return __builtin_assume_aligned(p, 16, p); }",
            "",
        ),
    ] {
        check_limit(&dir, code, message);
    }
}

/// Expects a refusal from both compilers.
fn both_refuse(dir: &Temp, code: &str) {
    let src = dir.0.join("refused.c");
    let obj = dir.0.join("refused.o");
    fs::write(&src, code).unwrap();
    for cc in [CC, NATIVE] {
        let r = Command::new(cc)
            .args(["-std=gnu11", "-c"])
            .arg(&src)
            .arg("-o")
            .arg(&obj)
            .output()
            .unwrap();
        assert_eq!(r.status.code(), Some(1), "{cc} {code}\n{r:?}");
        assert!(!obj.exists() && !r.stderr.is_empty());
    }
}

#[test]
fn transparent_unions_only_change_the_calls_they_allow() {
    let dir = Temp::new("transparent");
    let after = "union U { int *a; const char *b; } __attribute__((transparent_union));";
    let before = "union __attribute__((transparent_union)) U { int *a; const char *b; };";
    for union in [after, before] {
        for use_ in [
            "void f(union U); void g(double *p) { f(p); }",
            "void f(union U); void g(int n) { f(n); }",
            "struct S { int *p; }; void f(union U); void g(struct S s) { f(s); }",
            "void g(int *p) { union U u; u = p; }",
            "union U g(int *p) { return p; }",
        ] {
            both_refuse(&dir, &format!("{union} {use_}"));
        }
    }
    // The attribute belongs to the union that has it.
    both_refuse(
        &dir,
        "union U { int *a; char *b; }; void f(union U); void g(int *p) { f(p); }",
    );
    both_refuse(
        &dir,
        &format!(
            "{after} union V {{ int *a; char *b; }}; void f(union V); void g(int *p) {{ f(p); }}"
        ),
    );
    // A member that is no pointer.
    for use_ in [
        "void f(T); void g(double *p) { f(p); }",
        "struct S { long n; }; void f(T); void g(struct S s) { f(s); }",
        "void g(long n) { T t; t = n; }",
        "T g(long n) { return n; }",
    ] {
        both_refuse(
            &dir,
            &format!(
                "typedef union {{ int *p; long n; }} T __attribute__((transparent_union)); {use_}"
            ),
        );
    }
    // Both compilers ignore the attribute here, so that the union is an
    // ordinary one.
    for (union, member, why) in [
        ("struct U { int *a; }", "int *", "not a union"),
        (
            "union U { double a; int *b; }",
            "double",
            "floating first member",
        ),
        (
            "union U { int *b; int *a[2]; }",
            "int *",
            "members of different sizes",
        ),
        (
            "union U { int a; void *b; }",
            "int",
            "members of different sizes",
        ),
    ] {
        let code = format!(
            "{union} __attribute__((transparent_union)); void f({} U); void g({member} x) {{ f(x); }}",
            &union[..union.find(" U").unwrap()]
        );
        both_refuse(&dir, &code);
        check_limit(&dir, &code, why);
    }
    for (code, site) in [
        (
            "union __attribute__((transparent_union)) U; union U { int *a; };",
            "tag",
        ),
        (
            "union U { int *a; }; union U u __attribute__((transparent_union));",
            "object",
        ),
        (
            "union U { int *a; }; void h(union U u __attribute__((transparent_union)));",
            "parameter",
        ),
    ] {
        let code = format!("{code} void f(union U); void g(int *p) {{ f(p); }}");
        both_refuse(&dir, &code);
        check_limit(
            &dir,
            &code,
            &format!("warning: ignoring attribute 'transparent_union' on {site}"),
        );
    }
}

/// The members of a transparent union can name it again, or one that names
/// it. The comparison of two prototypes must end, whatever the compiler of
/// the platform does with them.
#[test]
fn transparent_unions_that_name_each_other() {
    let dir = Temp::new("transparent-recursive");
    let nested = |depth: usize, members: usize| {
        let mut code = String::from("union T U {");
        for i in 0..members {
            code += &format!(" void (*m{i})(union U);");
        }
        code += " }; typedef void F0(int);\n";
        for i in 1..=depth {
            code += &format!("typedef void F{i}(F{} *);\n", i - 1);
        }
        code + &format!("void g(union U); void g(F{depth} *);")
    };
    for (code, same) in [
        (
            "union T U { void (*f)(union U); }; void g(union U); void g(void (*)(union U));"
                .to_owned(),
            true,
        ),
        (
            "union V; union T U { void (*f)(union V); }; union T V { void (*f)(union U); };
            void g(union U); void g(union V);"
                .to_owned(),
            false,
        ),
        (
            "union T U { void (*f)(void (*)(union U)); }; union T V { void (*f)(void (*)(union V)); };
            void g(union U); void g(void (*)(union V));"
                .to_owned(),
            true,
        ),
        (
            "union T U { void (*f)(void (*)(union U)); }; union T V { void (*f)(int (*)(union V)); };
            void g(union U); void g(void (*)(union V));"
                .to_owned(),
            false,
        ),
        // One path for each member at each depth.
        (nested(60, 2), false),
        (nested(20_000, 1), false),
    ] {
        let code = code.replace(" T ", " __attribute__((transparent_union)) ");
        if same {
            let (status, err) = bounded(&dir, &code, "transparent unions");
            assert!(status.success(), "{status} {err}\n{code}");
        } else {
            check_limit(&dir, &code, "conflicting");
        }
    }
}

/// Callers and callees from both compilers agree on where a transparent
/// union goes.
#[test]
fn transparent_unions_between_compilers() {
    let dir = Temp::new("transparent-abi");
    let common = r#"
int printf(const char *, ...);
struct longs { long a, b; }; struct mixed { long c; const int *d; };
struct big { long a[4]; }; struct big2 { long a, b, c, d; };
struct one { const int *p; };
#define TRANSPARENT __attribute__((transparent_union))
typedef union { const int *p; long n; } T1 TRANSPARENT;
typedef union { signed char a; unsigned char b; } T2 TRANSPARENT;
typedef union { struct longs a; struct mixed b; } T3 TRANSPARENT;
typedef union { struct big a; struct big2 b; } T4 TRANSPARENT;
typedef union { struct one a; const int *b; } T5 TRANSPARENT;
typedef union { short a; unsigned short b; } T6 TRANSPARENT;
#define EACH(X) X(1) X(2) X(3) X(4) X(5) X(6)
#define PROTOTYPE(n) void early##n(int, T##n); void late##n(int, long, long, long, long, long, long, T##n, char, T##n, long); void var##n(int, T##n, ...);
EACH(PROTOTYPE)
"#;
    let callee = r#"
#define FIRST(n, u) n == 1 ? *u.p : n == 2 ? u.a
static void show1(int k, T1 u) { printf("%ld ", k ? u.n : *u.p); }
static void show2(int k, T2 u) { printf("%d ", k ? u.b : u.a); }
static void show3(int k, T3 u) { printf("%ld ", k ? u.b.c + *u.b.d : u.a.a * 10 + u.a.b); }
static void show4(int k, T4 u) { printf("%ld ", k ? u.b.a * 10 + u.b.d : u.a.a[0] + u.a.a[3]); }
static void show5(int k, T5 u) { printf("%d ", k ? *u.b : *u.a.p); }
static void show6(int k, T6 u) { printf("%d ", k ? u.b : u.a); }
#define DEFINE(n) \
    void early##n(int k, T##n u) { show##n(k, u); } \
    void late##n(int k, long a, long b, long c, long d, long e, long f, T##n u, char g, T##n v, long h) { \
        show##n(k, u); show##n(k, v); printf("%ld ", a + b + c + d + e + f + g + h); } \
    void var##n(int k, T##n u, ...) { \
        __builtin_va_list l; __builtin_va_start(l, u); show##n(k, u); printf("%d ", __builtin_va_arg(l, int)); __builtin_va_end(l); }
EACH(DEFINE)
"#;
    let caller = r#"
#define CALL(n, k, x) early##n(k, x); late##n(k, 1, 2, 3, 4, 5, 6, x, 7, x, 8); var##n(k, x, 9)
int main(void) {
    static const int x = 7;
    struct longs longs = {1, 2}; struct mixed mixed = {3, &x};
    struct big big = {{4, 5, 6, 7}}; struct big2 big2 = {8, 9, 10, 11};
    struct one one = {&x};
    CALL(1, 0, &x); CALL(1, 1, -3L); CALL(1, 1, ((T1){.n = 5}));
    CALL(2, 0, (signed char)-3); CALL(2, 1, (unsigned char)200);
    CALL(3, 0, longs); CALL(3, 1, mixed); CALL(3, 1, ((T3){.b = mixed}));
    CALL(4, 0, big); CALL(4, 1, big2);
    CALL(5, 0, one); CALL(5, 1, &x);
    CALL(6, 0, (short)-3); CALL(6, 1, (unsigned short)60000);
    return 0;
}
"#;
    let sources = [callee, caller].map(|code| {
        let path = dir.0.join(if code == callee {
            "callee.c"
        } else {
            "caller.c"
        });
        fs::write(&path, format!("{common}{code}")).unwrap();
        path
    });
    // AArch64 GCC ignores transparent_union on T4 (32 bytes). Clang
    // accepts both implicit member conversions and passes it indirectly.
    let cc = if cfg!(target_arch = "aarch64") { clang() } else { CC };
    let exe = dir.0.join("test");
    for level in LEVELS {
        let outputs = [(cc, cc), (NATIVE, cc), (cc, NATIVE), (NATIVE, NATIVE)].map(|ccs| {
            let objects = [dir.0.join("callee.o"), dir.0.join("caller.o")];
            compile(ccs.0, level, &[&sources[0]], &objects[0]);
            compile(ccs.1, level, &[&sources[1]], &objects[1]);
            compile(CC, level, &[&objects[0], &objects[1]], &exe);
            execute(&exe, &[])
        });
        assert_eq!(outputs[0].0, 0);
        assert!(outputs[0].1.starts_with(b"7 7 7 36 7 9 -3 -3 -3 36 "));
        for (i, output) in outputs.iter().enumerate() {
            assert_eq!(output, &outputs[0], "{level} {i}");
        }
    }
}

const TARGETS: [&str; 3] = [
    "aarch64-apple-darwin",
    "x86_64-unknown-linux-gnu",
    "aarch64-unknown-linux-gnu",
];
/// Whether the compiler accepts `code` for `target`, and what it says.
fn compile_for(dir: &Temp, target: &str, code: &str) -> (bool, String) {
    let src = dir.0.join("case.c");
    let obj = dir.0.join("case.o");
    let _ = fs::remove_file(&obj);
    fs::write(&src, code).unwrap();
    let r = Command::new(NATIVE)
        .args(["--target", target, "-c"])
        .arg(&src)
        .arg("-o")
        .arg(&obj)
        .output()
        .unwrap();
    assert_eq!(r.status.success(), obj.exists(), "{target} {code}");
    (r.status.success(), String::from_utf8(r.stderr).unwrap())
}

/// GCC and Clang warn about an attribute that means nothing where it is, and
/// a program that asks for it with __has_attribute relies on that.
#[test]
fn misplaced_attributes_are_ignored_with_a_warning() {
    let dir = Temp::new("misplaced");
    let run = |target: &str, code: &str| compile_for(&dir, target, code);
    let [apple, linux, arm] = TARGETS;
    for (attribute, code, site) in [
        (
            "packed",
            "void f(void) __attribute__((packed));",
            "function",
        ),
        (
            "packed",
            "struct X { int n; }; struct __attribute__((packed)) X;",
            "tag",
        ),
        (
            "packed",
            "__attribute__((packed)) int;",
            "empty declaration",
        ),
        ("packed", "int n __attribute__((packed));", "object"),
        ("weak", "enum E { A __attribute__((weak)) };", "enumerator"),
        (
            "weak",
            "struct X { int a __attribute__((weak)); };",
            "member",
        ),
        ("weak", "typedef int T __attribute__((weak));", "typedef"),
        ("noinline", "int x __attribute__((noinline));", "object"),
        ("used", "void f(int x __attribute__((used)));", "parameter"),
        (
            "constructor",
            "int x __attribute__((constructor));",
            "object",
        ),
        (
            "returns_twice",
            "int x __attribute__((returns_twice));",
            "object",
        ),
        ("gnu_inline", "int x __attribute__((gnu_inline));", "object"),
        (
            "visibility",
            "struct X { int a __attribute__((visibility(\"hidden\"))); };",
            "member",
        ),
    ] {
        for target in [apple, linux, arm] {
            let want = format!("warning: ignoring attribute '{attribute}' on {site}\n");
            assert_eq!(run(target, code), (true, want), "{target} {code}");
        }
    }
    // The compiler of the platform decides if there is an effect.
    let aligned = "enum E { A } __attribute__((aligned(16)));";
    let check = "_Static_assert(_Alignof(enum E) == 16, \"\");";
    assert_eq!(
        run(apple, &format!("{aligned} {check}")),
        (true, String::new())
    );
    let check = check.replace("16", "4");
    assert_eq!(
        run(linux, &format!("{aligned} {check}")),
        (
            true,
            "warning: ignoring attribute 'aligned' on enum\n".to_owned()
        )
    );
    let cast = "int f(double x) { return (int __attribute__((aligned(16))))x; }";
    assert_eq!(run(linux, cast), (true, String::new()));
    assert_eq!(
        run(apple, cast),
        (
            true,
            "warning: ignoring attribute 'aligned' on type name\n".to_owned()
        )
    );
    // GCC gives the attribute of this typedef a union of its own.
    let small = "union U { signed char a; unsigned char b; }; \
        typedef union U T __attribute__((transparent_union));";
    assert_eq!(run(apple, small), (true, String::new()));
    let (accepted, error) = run(linux, small);
    assert!(!accepted && error.contains("unsupported transparent typedef"));
}

/// GCC ignores what the tag of a record says before its members. Clang on
/// Darwin gives it to the definition in the same scope.
#[test]
fn attributes_of_a_tag_before_the_members() {
    let dir = Temp::new("tags");
    let plain = [8, 4, 4];
    let attributes = [
        ("packed", "__attribute__((packed))", [5, 1, 1]),
        ("aligned", "__attribute__((aligned(16)))", [16, 16, 4]),
        ("packed", "__attribute__((packed, aligned(2)))", [6, 2, 1]),
    ];
    let host = cfg!(target_os = "macos");
    let checks = |[size, align, offset]: [usize; 3]| {
        format!(
            "_Static_assert(sizeof(struct X) == {size}, \"size\");
            _Static_assert(_Alignof(struct X) == {align}, \"alignment\");
            _Static_assert(__builtin_offsetof(struct X, i) == {offset}, \"offset\");"
        )
    };
    let reference = |code: &str| {
        let src = dir.0.join("reference.c");
        fs::write(&src, code).unwrap();
        let mut cmd = Command::new(CC);
        cmd.args(["-std=gnu11", "-w", "-fsyntax-only"]).arg(src);
        let r = cmd.output().unwrap();
        assert!(r.status.success(), "{CC} {code}\n{r:?}");
    };
    let members = "{ char c; int i; };";
    // The tag with an attribute, and whether it is in the scope of the
    // definition.
    for (before, inherits) in [
        ("struct A X;", true),
        ("struct X; struct A X;", true),
        ("struct A X; struct X;", true),
        ("struct A X *p;", true),
        ("struct X; struct A X *p;", true),
        ("typedef struct A X T;", true),
        ("typedef struct A X *T;", true),
        ("extern struct A X x;", true),
        ("struct A X f(void);", true),
        ("struct Y { struct A X *p; };", true),
        ("int n = sizeof(struct A X *);", true),
        ("void *f(void *p) { return (struct A X *)p; }", false),
        ("int f(void) { struct A X; return 0; }", false),
        ("int f(struct A X *p);", false),
        ("int f(struct A X *p) { return !p; }", false),
        ("typedef int F(struct A X *);", false),
    ] {
        for (name, attribute, layout) in attributes {
            let before = before.replace(" A ", &format!(" {attribute} "));
            let code = |apple: bool| {
                let layout = if apple && inherits { layout } else { plain };
                format!("{before} struct X {members} {}", checks(layout))
            };
            reference(&code(host));
            for target in TARGETS {
                let apple = target == TARGETS[0];
                let code = code(apple);
                let (accepted, message) = compile_for(&dir, target, &code);
                assert!(accepted, "{target} {code}\n{message}");
                if inherits {
                    let warning = format!("warning: ignoring attribute '{name}' on tag\n");
                    assert_eq!(message.contains(&warning), !apple, "{target} {code}");
                }
            }
        }
    }
    // All the tags count, those of the members do not, and a scope has its
    // own ones.
    let (packed, aligned) = (attributes[0].1, "__attribute__((aligned(2)))");
    for (code, layout) in [
        (
            format!("struct {packed} X; struct {aligned} X *p; struct X {members}"),
            [6, 2, 1],
        ),
        (
            format!("struct {packed} X; struct {aligned} X {members}"),
            [6, 2, 1],
        ),
        (
            format!("struct X {{ char c; int i; struct {packed} X *p[]; }};"),
            [8, 8, 4],
        ),
        (
            format!(
                "struct {packed} X; void f(void) {{ struct X {members} C }} struct X {members}"
            ),
            [5, 1, 1],
        ),
        (format!("struct X {members} struct {packed} X *p;"), plain),
    ] {
        let code = |apple: bool| {
            // An array of pointers has the alignment of a pointer.
            let ignored = if layout[1] == 8 { layout } else { plain };
            let layout = if apple { layout } else { ignored };
            format!("{} {}", code.replace('C', &checks(plain)), checks(layout))
        };
        reference(&code(host));
        for target in TARGETS {
            let code = code(target == TARGETS[0]);
            let (accepted, message) = compile_for(&dir, target, &code);
            assert!(accepted, "{target} {code}\n{message}");
        }
    }
    let union = format!(
        "union {packed} U; union U {{ char c; int i; }};
        _Static_assert(sizeof(union U) == 4 && _Alignof(union U) == ALIGN, \"\");"
    );
    let union = |apple: bool| union.replace("ALIGN", if apple { "1" } else { "4" });
    reference(&union(host));
    for target in TARGETS {
        assert!(compile_for(&dir, target, &union(target == TARGETS[0])).0);
    }
    let other_scope = format!(
        "void f(void) {{ enum {packed} E; }} enum E {{ B }}; _Static_assert(sizeof(enum E) == 4, \"\");"
    );
    reference(&other_scope);
    for target in TARGETS {
        assert!(compile_for(&dir, target, &other_scope).0);
    }
    // Clang also gives them to the body of a function from its parameters,
    // and to an enum. Forge refuses these instead of another layout.
    for (code, message) in [
        (
            format!(
                "int f(struct {packed} X *p) {{ struct X {members} return sizeof(struct X); }}"
            ),
            "unsupported definition of a record with attributes in the parameters",
        ),
        (
            format!("enum {packed} E; enum E {{ B }};"),
            "unsupported definition of an enum with attributes on a tag before it",
        ),
        (
            "enum __attribute__((aligned(16))) E; enum E { B };".to_owned(),
            "unsupported definition of an enum with attributes on a tag before it",
        ),
    ] {
        for target in TARGETS {
            let (accepted, error) = compile_for(&dir, target, &code);
            assert_eq!(accepted, target != TARGETS[0], "{target} {code}\n{error}");
            assert!(accepted || error.contains(message), "{target} {error}");
        }
    }
}

/// An alias of a static function or object, of a later one, or of another
/// alias. Clang has none on Darwin.
#[test]
fn aliases_of_any_definition() {
    use object::{Object, ObjectSymbol};
    let dir = Temp::new("alias-targets");
    let code = r#"
int printf(const char *, ...);
#define ALIAS(x) __attribute__((alias(x)))
#define WEAK_ALIAS(x) __attribute__((weak, alias(x)))
#define NOINLINE __attribute__((noinline))
static void dummy(void) {}
extern __typeof__(dummy) lock WEAK_ALIAS("dummy"), unlock WEAK_ALIAS("dummy");
int later(int) ALIAS("target");
static int chain(int) ALIAS("later");
static NOINLINE int target(int x) { return x * 3; }
extern int shared ALIAS("counter");
static int counter = 3;
extern int replaceable WEAK_ALIAS("counter");
static int *const addresses[] = {&counter, &shared, &replaceable};
/* The optimizer must not take these names for different objects. */
static NOINLINE int strong(int n) { counter = n; shared = n + 1; return counter; }
static NOINLINE int weak(int n) { counter = n; replaceable = n + 2; return counter; }
static NOINLINE int loop(int n) {
    int s = 0;
    for (int i = 0; i < n; i++) { counter += i; s += shared + replaceable; }
    return s;
}
int main(int argc, char **argv) {
    lock();
    unlock();
    printf("%d %d %d\n", later(argc), chain(argc + 1), target(argc + 2));
    int a = strong(argc + 4), b = weak(argc + 8), c = loop(argc + 5);
    printf("%d %d %d %d %d\n", a, b, c, counter, replaceable);
    int (*volatile f)(int) = later, (*volatile g)(int) = target;
    printf("%d %d\n", f == g, addresses[argc] == addresses[argc + 1]);
    return 0;
}
"#;
    let src = dir.0.join("test.c");
    let exe = dir.0.join("test");
    fs::write(&src, code).unwrap();
    let ccs: &[&str] = if cfg!(target_os = "macos") {
        &[NATIVE]
    } else {
        &[CC, NATIVE]
    };
    for level in LEVELS {
        for cc in ccs {
            compile(cc, level, &[&src], &exe);
            let want = b"3 6 9\n6 11 202 26 26\n1 1\n".to_vec();
            assert_eq!(execute(&exe, &["x"][..0]), (0, want), "{cc} {level}");
        }
    }
    let bytes = object_with(&dir, code, "x86_64-unknown-linux-gnu", &["-O2"]);
    let file = object::File::parse(&*bytes).unwrap();
    let symbol = |name: &str| file.symbols().find(|s| s.name() == Ok(name));
    for (alias, target, weak) in [
        ("lock", "dummy", true),
        ("later", "target", false),
        ("shared", "counter", false),
        ("replaceable", "counter", true),
    ] {
        let (a, t) = (symbol(alias).unwrap(), symbol(target).unwrap());
        assert_eq!(a.address(), t.address(), "{alias}");
        assert_eq!(a.section_index(), t.section_index(), "{alias}");
        assert!(a.is_global() && t.is_local() && a.is_weak() == weak);
    }
    assert!(symbol("chain").is_none());

    for (code, message) in [
        ("int g(int) A(\"f\");", "unknown target of alias 'f'"),
        (
            "int f(int); int g(int) A(\"f\");",
            "undefined target of alias 'f'",
        ),
        (
            "int f(int) A(\"g\"); int g(int) A(\"f\");",
            "cycle in the target of alias",
        ),
        (
            "int f = 1; int g(int) A(\"f\");",
            "wrong kind for the target of alias 'f'",
        ),
        (
            "int f(int x) { return x; } extern int g A(\"f\");",
            "wrong kind for the target of alias 'f'",
        ),
        (
            "int f(int x) { return x; } int g(int) A(\"f\"); int g(int x) { return x; }",
            "conflicting definition of alias 'g'",
        ),
        (
            "int f(int x) { return x; } int g(int x) { return x; } int g(int) A(\"f\");",
            "duplicate alias definition of 'g'",
        ),
    ] {
        let code = code
            .replace("A(", "__attribute__((alias(")
            .replace("\")", "\")))");
        if cfg!(not(target_os = "macos")) {
            both_refuse(&dir, &code);
        }
        check_limit(&dir, &code, message);
    }
    for (code, message) in [
        (
            "int f(int x) { return x; } void h(void) { extern int g(int) __attribute__((alias(\"f\"))); }",
            "alias requires a declaration at file scope",
        ),
        (
            "__thread int f = 1; extern int g __attribute__((alias(\"f\")));",
            "thread-local mismatch with the target of alias 'f'",
        ),
        (
            "static int f(int x) { return x; } static long g(long, long) __attribute__((alias(\"f\"))); long h(void) { return g(1, 2); }",
            "unsupported call of 'g'",
        ),
    ] {
        check_limit(&dir, code, message);
    }
    let code = "__thread int f __attribute__((weak)) = 1; extern __thread int g __attribute__((alias(\"f\"))); int h(void) { return f + g; }";
    for target in TARGETS {
        let (accepted, message) = compile_for(&dir, target, code);
        let refusal = "unsupported use of thread-local 'g' under two names, one of them weak";
        assert_eq!(accepted, target != TARGETS[0], "{target} {message}");
        assert!(accepted || message.contains(refusal), "{message}");
    }
}

/// Another file can replace a weak definition. The aliases of this file still
/// name the one that is here.
#[test]
fn aliases_of_a_weak_definition_that_is_replaced() {
    let dir = Temp::new("alias-weak-target");
    let weak = r#"
int printf(const char *, ...);
#define ALIAS(x) __attribute__((alias(x)))
#define WEAK __attribute__((weak))
#define NOINLINE __attribute__((noinline))
int cfg WEAK = 1;
extern int cfg_default ALIAS("cfg");
static int cfg_own ALIAS("cfg");
int dflt(void) { return cfg_default; }
static int own(void) { return cfg_own; }
WEAK NOINLINE int hook(int x) { return x + 1; }
int hook_default(int) ALIAS("hook");
static int hook_own(int) ALIAS("hook");
extern const int limits[2];
WEAK const int limits[2] = {3, 4};
extern const int limits_default[2] ALIAS("limits");
int zero[3] WEAK;
static int zero_own[3] ALIAS("zero");
static int *const pointers[] = {&cfg, &cfg_default, &cfg_own};
static int (*const functions[])(int) = {hook, hook_default, hook_own};
/* These names are one object only if nothing replaces it. */
static NOINLINE int data(int n) { cfg = n; cfg_default = n + 1; cfg_own += 2; return cfg; }
static NOINLINE int memory(int n) { *pointers[0] = n; *pointers[1] = n + 1; return *pointers[0]; }
static NOINLINE int array(int n) { zero[n] = 5; zero_own[n] = 6; return zero[n]; }
int main(int argc, char **argv) {
    printf("%d %d %d\n", cfg, dflt(), own());
    printf("%d %d %d\n", hook(argc), hook_default(argc), hook_own(argc));
    printf("%d %d %d\n", limits[argc], limits_default[argc], limits_default[1]);
    int a = data(argc + 4);
    printf("%d %d %d %d\n", a, *pointers[0], *pointers[argc], *pointers[argc + 1]);
    for (int i = 0; i < 3; i++) printf("%d ", functions[(i + argc) % 3](argc + 6));
    printf("%d %d\n", memory(argc), array(argc));
    return 0;
}
"#;
    // Apple's linker prefers a weak definition to a tentative one.
    let strong = "int cfg = 2, zero[3] = {0}; int hook(int x) { return x + 100; }
        extern const int limits[2]; const int limits[2] = {30, 40};";
    let [weak_c, strong_c] = [("weak.c", weak), ("strong.c", strong)].map(|(name, code)| {
        let path = dir.0.join(name);
        fs::write(&path, code).unwrap();
        path
    });
    let [weak_o, strong_o, exe] = ["weak.o", "strong.o", "test"].map(|name| dir.0.join(name));
    // Clang has no aliases on Darwin.
    let ccs: &[&str] = if cfg!(target_os = "macos") {
        &[NATIVE]
    } else {
        &[CC, NATIVE]
    };
    let alone = "1 1 1\n2 2 2\n4 4 4\n8 8 8 8\n8 8 8 2 6\n";
    let replaced = "2 1 1\n101 2 2\n40 4 4\n5 5 8 8\n8 8 107 1 5\n";
    for level in LEVELS {
        for cc in ccs {
            compile(cc, level, &[&weak_c], &weak_o);
            compile(CC, level, &[&weak_o], &exe);
            let want = (0, alone.as_bytes().to_vec());
            assert_eq!(execute(&exe, &[]), want, "{cc} {level}");
            for other in [CC, NATIVE] {
                compile(other, level, &[&strong_c], &strong_o);
                for objects in [[&*weak_o, &*strong_o], [&*strong_o, &*weak_o]] {
                    compile(CC, level, &objects, &exe);
                    let want = (0, replaced.as_bytes().to_vec());
                    assert_eq!(execute(&exe, &[]), want, "{cc} {other} {level}");
                }
            }
        }
    }
    // The linker has the names of the source, and those of the static
    // aliases are no longer needed.
    use object::{Object, ObjectSymbol};
    for target in &TARGETS[1..] {
        let bytes = object_with(&dir, weak, target, &["-O2"]);
        let file = object::File::parse(&*bytes).unwrap();
        let symbol = |name: &str| file.symbols().find(|s| s.name() == Ok(name)).unwrap();
        for (name, default) in [("cfg", "cfg_default"), ("hook", "hook_default")] {
            let (weak, strong) = (symbol(name), symbol(default));
            assert!(weak.is_weak() && strong.is_global() && !strong.is_weak());
            assert_eq!(weak.address(), strong.address(), "{target} {name}");
            assert_eq!(weak.section_index(), strong.section_index());
            assert_eq!(weak.kind(), strong.kind());
        }
    }
}

/// A constructor that another file replaces starts the function of that file.
/// A static alias, used or not, still names the one that is here.
#[test]
fn constructors_that_have_a_static_alias() {
    use object::{Object, ObjectSection, ObjectSymbol, RelocationTarget};
    let dir = Temp::new("alias-constructor");
    let weak = r#"
int printf(const char *, ...);
#define ALIAS(x) __attribute__((alias(x)))
__attribute__((weak, constructor(201))) void unused(void) { printf("a "); }
static void unused_own(void) ALIAS("unused");
__attribute__((weak, constructor(202))) void used(void) { printf("b "); }
static void used_own(void) ALIAS("used");
__attribute__((constructor(203))) void strong(void) { printf("c "); }
static void strong_own(void) ALIAS("strong");
__attribute__((weak, constructor(204))) void plain(void) { printf("d "); }
int main(void) { printf("| "); used_own(); used(); strong_own(); plain(); printf("\n"); return 0; }
"#;
    let other = r#"
int printf(const char *, ...);
void unused(void) { printf("A "); }
void used(void) { printf("B "); }
void plain(void) { printf("D "); }
"#;
    let [weak_c, other_c] = [("weak.c", weak), ("other.c", other)].map(|(name, code)| {
        let path = dir.0.join(name);
        fs::write(&path, code).unwrap();
        path
    });
    let exe = dir.0.join("test");
    // Clang has no aliases on Darwin.
    let ccs: &[&str] = if cfg!(target_os = "macos") {
        &[NATIVE]
    } else {
        &[CC, NATIVE]
    };
    for level in ["-O0", "-O1", "-O2", "-O3"] {
        for cc in ccs {
            compile(cc, level, &[&weak_c], &exe);
            let want = (0, b"a b c d | b b c d \n".to_vec());
            assert_eq!(execute(&exe, &[]), want, "{cc} {level}");
            compile(cc, level, &[&weak_c, &other_c], &exe);
            let want = (0, b"A B c D | b B c D \n".to_vec());
            assert_eq!(execute(&exe, &[]), want, "{cc} {level}");
        }
        for target in TARGETS {
            let bytes = object_with(&dir, weak, target, &[level]);
            let file = object::File::parse(&*bytes).unwrap();
            let mut started = vec![];
            for section in file.sections() {
                let name = section.name().unwrap();
                if name.starts_with(".init_array") || name == "__mod_init_func" {
                    for (_, r) in section.relocations() {
                        let RelocationTarget::Symbol(symbol) = r.target() else {
                            panic!("{target} {level} {r:?}");
                        };
                        let symbol = file.symbol_by_index(symbol).unwrap();
                        started.push(symbol.name().unwrap().trim_start_matches('_').to_owned());
                    }
                }
            }
            started.sort();
            let want = ["plain", "strong", "unused", "used"];
            assert_eq!(started, want, "{target} {level}");
        }
    }
}

/// A program can also replace what a shared library exports. An alias in the
/// library still names the definition that is there.
#[cfg(target_os = "linux")]
#[test]
fn aliases_in_a_shared_library() {
    let dir = Temp::new("alias-shared");
    let library = r#"
int printf(const char *, ...);
#define ALIAS(x) __attribute__((alias(x)))
#define NOINLINE __attribute__((noinline))
__attribute__((constructor)) void start(void) { printf("library "); }
static void start_own(void) ALIAS("start");
int cfg = 1;
extern int cfg_default ALIAS("cfg"), cfg_other ALIAS("cfg");
extern int cfg_hidden __attribute__((visibility("hidden"), alias("cfg")));
static int cfg_own ALIAS("cfg");
NOINLINE int hook(int x) { return x + 1; }
static int hook_own(int) ALIAS("hook");
int hook_default(int) ALIAS("hook");
static int kept = 5;
extern int kept_default ALIAS("kept");
static int *const pointers[] = {&cfg, &cfg_default, &cfg_other, &cfg_hidden, &cfg_own};
__thread int local = 3;
extern __thread int local_default ALIAS("local");
int read(int i) { return *pointers[i]; }
int data(int n) { cfg = n; cfg_default = n + 1; cfg_own += 2; cfg_other += 4; return cfg_hidden * 100 + cfg; }
int call(int x) { return hook(x) * 10000 + hook_own(x) * 100 + hook_default(x); }
int both(int n) { kept = n; kept_default = n + 1; return kept; }
int thread(int n) { local += n; return local_default; }
"#;
    let program = r#"
int printf(const char *, ...);
int read(int), data(int), call(int), both(int), thread(int);
#ifdef REPLACE
int cfg = 2, cfg_other = 3, kept_default = 4;
int hook(int x) { return x + 10; }
void start(void) { printf("program "); }
#endif
int main(void) {
    for (int i = 0; i < 5; i++) printf("%d ", read(i));
    printf("%d %d %d ", data(6), call(1), both(7));
    for (int i = 0; i < 5; i++) printf("%d ", read(i));
    printf("%d\n", thread(1));
    return 0;
}
"#;
    let [library_c, program_c] =
        [("library.c", library), ("program.c", program)].map(|(name, code)| {
            let path = dir.0.join(name);
            fs::write(&path, code).unwrap();
            path
        });
    let [object, shared, exe] = ["library.o", "liblibrary.so", "test"].map(|n| dir.0.join(n));
    let link = |args: &[&std::ffi::OsStr]| {
        let r = Command::new(CC).args(args).output().unwrap();
        assert!(r.status.success(), "{args:?} {r:?}");
    };
    for level in LEVELS {
        for cc in [CC, NATIVE] {
            let mut cmd = Command::new(cc);
            cmd.args([level, "-fPIC", "-c"]).arg(&library_c);
            let r = cmd.arg("-o").arg(&object).output().unwrap();
            assert!(r.status.success(), "{cc} {level} {r:?}");
            link(&[
                "-shared".as_ref(),
                object.as_ref(),
                "-o".as_ref(),
                shared.as_ref(),
            ]);
            for (option, want) in [
                (
                    "-DKEEP",
                    "library 1 1 1 1 1 1313 20202 8 13 13 13 13 13 4\n",
                ),
                ("-DREPLACE", "program 2 1 3 1 1 906 110202 7 6 9 7 9 9 4\n"),
            ] {
                link(&[
                    option.as_ref(),
                    program_c.as_ref(),
                    shared.as_ref(),
                    "-o".as_ref(),
                    exe.as_ref(),
                ]);
                let want = (0, want.as_bytes().to_vec());
                assert_eq!(execute(&exe, &[]), want, "{cc} {level} {option}");
            }
        }
    }
}

/// The same with thread-local objects, in the first thread and in another one.
#[test]
fn thread_local_aliases_in_a_shared_library() {
    let dir = Temp::new("alias-thread");
    let library = r#"
#define ALIAS(x) __attribute__((alias(x)))
#define NOINLINE __attribute__((noinline))
/* Only the alias is used. */
__thread int a = 1, b = 2, c = 3;
__attribute__((weak)) __thread int d = 4;
extern __thread int a_alias ALIAS("a"), d_alias ALIAS("d");
extern __thread int b_alias __attribute__((visibility("hidden"), alias("b")));
static __thread int c_alias ALIAS("c");
int alone(int i) { int *const p[] = {&a_alias, &b_alias, &c_alias, &d_alias}; return *p[i]; }
/* Both names are. They are one object only if nothing replaces it. */
__thread int x = 10;
extern __thread int x_alias ALIAS("x");
int both(int n) { x = n; x_alias = n + 1; return x * 100 + x_alias; }
__thread int y = 20;
static __thread int y_alias ALIAS("y");
int own(int n) { y = n; y_alias = n + 1; return y * 100 + y_alias; }
static __thread int s = 30;
extern __thread int s_alias ALIAS("s");
int inside(int n) { s = n; s_alias = n + 1; return s * 100 + s_alias; }
__thread int z[4];
static __thread int z_alias[4] ALIAS("z");
NOINLINE int loop(int n) {
    int sum = 0;
    for (int i = 0; i < 4; i++) { z[i] = n + i; z_alias[i] += i; sum += z[i]; }
    return sum;
}
int same(void) { return (&x == &x_alias) + (&y == &y_alias) + (&s == &s_alias) + (z == z_alias); }
"#;
    let program = r#"
#include <pthread.h>
#include <stdio.h>
int alone(int), both(int), own(int), inside(int), loop(int), same(void);
#ifdef REPLACE
__thread int a = 101, b = 102, c = 103, d = 104, x = 110, y = 120, s_alias = 130, z[4];
#endif
static void *run(void *arg) {
    for (int i = 0; i < 4; i++) printf("%d ", alone(i));
    printf("%d %d %d %d %d\n", both(5), own(7), inside(9), loop(3), same());
    return arg;
}
int main(void) {
    pthread_t thread;
    run(0);
    return pthread_create(&thread, 0, run, 0) || pthread_join(thread, 0);
}
"#;
    let [library_c, program_c] =
        [("library.c", library), ("program.c", program)].map(|(name, code)| {
            let path = dir.0.join(name);
            fs::write(&path, code).unwrap();
            path
        });
    let [object, shared, exe] = ["library.o", "liblibrary.so", "test"].map(|n| dir.0.join(n));
    let run = |cc: &str, args: &[&str], files: &[&Path], out: &Path| {
        let mut cmd = Command::new(cc);
        let r = cmd.args(args).args(files).arg("-o").arg(out);
        let r = r.output().unwrap();
        assert!(r.status.success(), "{cmd:?} {r:?}");
    };
    let alone = "1 2 3 4 606 808 1010 24 4\n";
    // Clang has no aliases on Darwin. A library there uses its own definitions.
    let (ccs, replaced): (&[&str], _) = if cfg!(target_os = "macos") {
        (&[NATIVE], alone)
    } else {
        (&[CC, NATIVE], "1 2 3 4 506 708 910 18 0\n")
    };
    for level in ["-O0", "-O1", "-O2", "-O3"] {
        for cc in ccs {
            run(cc, &[level, "-fPIC", "-c"], &[&library_c], &object);
            run(CC, &["-shared"], &[&object], &shared);
            for (option, library, want) in [
                ("-DKEEP", &object, alone),
                ("-DKEEP", &shared, alone),
                ("-DREPLACE", &shared, replaced),
            ] {
                run(CC, &["-pthread", option], &[&program_c, library], &exe);
                let want = (0, want.repeat(2).into_bytes());
                assert_eq!(execute(&exe, &[]), want, "{cc} {level} {option}");
            }
        }
    }
    // Clang and GCC name the alias too, or the definition if it is static.
    use object::{Object, ObjectSection, ObjectSymbol, RelocationTarget};
    for (alias, want) in [
        ("extern __thread int own ALIAS;", "own"),
        ("extern __thread int own HIDDEN ALIAS;", "own"),
        ("static __thread int own ALIAS;", "t.local"),
    ] {
        let code = format!("__thread int t = 1; {alias} int get(void) {{ return own; }}")
            .replace("ALIAS", "__attribute__((alias(\"t\")))")
            .replace("HIDDEN", "__attribute__((visibility(\"hidden\")))");
        for target in &TARGETS[1..] {
            for level in ["-O0", "-O2"] {
                let bytes = object_with(&dir, &code, target, &[level]);
                let file = object::File::parse(&*bytes).unwrap();
                let names: Vec<&str> = file
                    .sections()
                    .filter(|s| s.name().unwrap().starts_with(".text"))
                    .flat_map(|s| s.relocations())
                    .map(|(_, r)| match r.target() {
                        RelocationTarget::Symbol(s) => file.symbol_by_index(s).unwrap().name(),
                        other => panic!("{target} {other:?}"),
                    })
                    .map(Result::unwrap)
                    .collect();
                assert!(names.contains(&want), "{target} {level} {alias} {names:?}");
                assert!(!names.contains(&"t"), "{target} {level} {alias} {names:?}");
            }
        }
    }
}

/// A constant thread-local pointer to an alias is still thread-local: each
/// thread has its own, and the optimizer reads none of them.
#[test]
fn thread_local_constant_pointers_to_an_alias() {
    use object::{Object, ObjectSymbol};
    let dir = Temp::new("alias-thread-pointer");
    let code = r#"
int printf(const char *, ...);
#define NOINLINE __attribute__((noinline))
int x = 1;
extern int y __attribute__((alias("x")));
static int counter = 3;
extern int other __attribute__((weak, alias("counter")));
__thread int before = 8;
__thread int *const strong = &y;
__thread int *const weak = &other;
static __thread int *const table[2] = {&counter, &other};
static __thread const struct { long n; int *p; } record = {1, &other};
static NOINLINE int a(int n) { x = n; return *strong; }
static NOINLINE int b(int n) { counter = n; *weak = n + 1; return counter; }
static NOINLINE int c(int n) { counter = n; *table[1] = n + 2; return *table[0]; }
static NOINLINE int d(int n) { counter = n; *record.p = n + 3; return counter; }
static NOINLINE int e(int n) { static __thread int *const p = &other; *p = n; counter = n + 4; return *p; }
int main(int argc, char **argv) {
    int n = argc + 4;
    printf("%d %d %d ", a(n), b(n), c(n));
    printf("%d %d %d\n", d(n), e(n), before);
    return 0;
}
"#;
    let [src, other] = [("test.c", code), ("other.c", "int other = 7;")].map(|(name, code)| {
        let path = dir.0.join(name);
        fs::write(&path, code).unwrap();
        path
    });
    let exe = dir.0.join("test");
    // Clang has no aliases on Darwin.
    let ccs: &[&str] = if cfg!(target_os = "macos") {
        &[NATIVE]
    } else {
        &[CC, NATIVE]
    };
    for level in ["-O0", "-O1", "-O2", "-O3"] {
        for cc in ccs {
            compile(cc, level, &[&src], &exe);
            let want = (0, b"5 6 7 8 9 8\n".to_vec());
            assert_eq!(execute(&exe, &[]), want, "{cc} {level}");
            compile(cc, level, &[&src, &other], &exe);
            let want = (0, b"5 5 5 5 5 8\n".to_vec());
            assert_eq!(execute(&exe, &[]), want, "{cc} {level}");
        }
        for target in TARGETS {
            let bytes = object_with(&dir, code, target, &[level]);
            let file = object::File::parse(&*bytes).unwrap();
            for name in ["before", "strong", "weak"] {
                let is = |s: &object::Symbol| s.name().unwrap().trim_start_matches('_') == name;
                let kind = file.symbols().find(is).unwrap().kind();
                assert_eq!(kind, object::SymbolKind::Tls, "{target} {level} {name}");
            }
        }
    }
}

/// The optimizer reads the addresses in constant objects. Those of an object
/// and of its weak alias must not become two objects.
#[test]
fn weak_aliases_in_constant_objects() {
    let dir = Temp::new("alias-constant");
    let code = r#"
int printf(const char *, ...);
#define NOINLINE __attribute__((noinline))
static int counter = 3;
extern int other __attribute__((weak, alias("counter")));
static int *const pointer = &other;
static int *const table[2] = {&counter, &other};
static int *const *const nested = &pointer;
static const struct { long n; int *p; } record = {1, &other};
int *const visible = &other;
static NOINLINE int a(int n) { counter = n; *pointer = n + 1; return counter; }
static NOINLINE int b(int n) { counter = n; *table[1] = n + 2; return counter; }
static NOINLINE int c(int n) { counter = n; **nested = n + 3; return counter; }
static NOINLINE int d(int n) { counter = n; *record.p = n + 4; return counter; }
static NOINLINE int e(int n) { counter = n; *visible = n + 5; return *table[0]; }
static NOINLINE int f(int n) { static int *const p = &other; *p = n; counter = n + 6; return *p; }
int main(int argc, char **argv) {
    int n = argc + 4;
    printf("%d %d %d ", a(n), b(n), c(n));
    printf("%d %d %d\n", d(n), e(n), f(n));
    return 0;
}
"#;
    let [src, other] = [("test.c", code), ("other.c", "int other = 7;")].map(|(name, code)| {
        let path = dir.0.join(name);
        fs::write(&path, code).unwrap();
        path
    });
    let exe = dir.0.join("test");
    let ccs: &[&str] = if cfg!(target_os = "macos") {
        &[NATIVE]
    } else {
        &[CC, NATIVE]
    };
    for level in LEVELS {
        for cc in ccs {
            compile(cc, level, &[&src], &exe);
            let want = (0, b"6 7 8 9 10 11\n".to_vec());
            assert_eq!(execute(&exe, &[]), want, "{cc} {level}");
            compile(cc, level, &[&src, &other], &exe);
            let want = (0, b"5 5 5 5 5 5\n".to_vec());
            assert_eq!(execute(&exe, &[]), want, "{cc} {level}");
        }
    }
}

/// An alias of a zeroed object is at the place of that object, wherever it is
/// in `.bss` or `.tbss`, and so is the name that a static alias leaves behind.
#[test]
fn aliases_of_zeroed_objects() {
    use object::{Object, ObjectSymbol};
    let dir = Temp::new("alias-zeroed");
    let library = r#"
#define ALIAS(x) __attribute__((alias(x)))
T int pad[4];
T int t;
extern T int own ALIAS("t"), again __attribute__((weak, alias("own")));
T long wide = 0;
extern T long wide_alias ALIAS("wide");
static T short s;
extern T short s_alias ALIAS("s");
T int u;
static T int u_alias ALIAS("u");
T int full = 3;
extern T int full_alias ALIAS("full");
void set(int n) { pad[0] = n; t = n + 1; wide = n + 2; s = n + 3; u_alias = n + 4; full = n + 5; }
int get(void) { return own; }
"#;
    let program = r#"
int printf(const char *, ...);
void set(int);
int get(void);
extern T int pad[4], own, again, u, full_alias;
extern T long wide_alias;
extern T short s_alias;
int main(void) {
    set(5);
    printf("%d %d %d %d ", pad[0], own, again, get());
    printf("%ld %d %d %d\n", wide_alias, s_alias, u, full_alias);
    return 0;
}
"#;
    let [object, exe] = ["library.o", "test"].map(|n| dir.0.join(n));
    for storage in ["", "__thread"] {
        let define = format!("#define T {storage}\n");
        // Clang has no aliases on Darwin.
        let ccs: &[&str] = if cfg!(target_os = "macos") {
            &[NATIVE]
        } else {
            &[CC, NATIVE]
        };
        let [library, program] = [("library.c", library), ("program.c", program)].map(|(n, c)| {
            let path = dir.0.join(n);
            fs::write(&path, format!("{define}{c}")).unwrap();
            path
        });
        for level in ["-O0", "-O1", "-O2", "-O3"] {
            for flags in [&[level][..], &[level, "-fdata-sections"]] {
                for cc in ccs {
                    let mut cmd = Command::new(cc);
                    cmd.args(flags).arg("-c").arg(&library).arg("-o");
                    let r = cmd.arg(&object).output().unwrap();
                    assert!(r.status.success(), "{cmd:?} {r:?}");
                    compile(CC, "-O0", &[&program, &object], &exe);
                    let want = (0, b"5 6 6 6 7 8 9 10\n".to_vec());
                    assert_eq!(execute(&exe, &[]), want, "{cc} {flags:?} {storage}");
                }
                let code = fs::read_to_string(&library).unwrap();
                for target in TARGETS {
                    let bytes = object_with(&dir, &code, target, flags);
                    let file = object::File::parse(&*bytes).unwrap();
                    let place = |name: &str| {
                        let is =
                            |s: &object::Symbol| s.name().unwrap().trim_start_matches('_') == name;
                        let s = file.symbols().find(is).unwrap();
                        (s.section_index().unwrap(), s.address())
                    };
                    for (name, alias) in [
                        ("t", "own"),
                        ("t", "again"),
                        ("wide", "wide_alias"),
                        ("full", "full_alias"),
                    ] {
                        assert_eq!(
                            place(name),
                            place(alias),
                            "{target} {flags:?} {storage} {alias}"
                        );
                    }
                }
            }
        }
    }
}

/// Constant objects can share a named section when one of them holds the
/// address of an alias. An object that the program can change still cannot.
#[test]
fn aliases_in_a_constant_section() {
    let dir = Temp::new("alias-section");
    let section = if cfg!(target_os = "macos") {
        "__DATA,__table"
    } else {
        "table"
    };
    let code = r#"
int printf(const char *, ...);
#define NOINLINE __attribute__((noinline))
#define TABLE __attribute__((section("SECTION")))
int x = 1;
extern int y __attribute__((alias("x")));
static int counter = 3;
extern int other __attribute__((weak, alias("counter")));
TABLE int *const a = &x;
TABLE int *const b = &y;
TABLE static int *const p = &other;
TABLE static int *const q = &counter;
static NOINLINE int direct(int n) { counter = n; *p = n + 1; return counter; }
static NOINLINE int both(int n) { *q = n; *p = n + 1; return *q; }
static NOINLINE int strong(int n) { x = n; *b = n + 1; return *a; }
int main(int argc, char **argv) {
    printf("%d %d ", *a, *b);
    printf("%d %d %d %d\n", direct(argc + 4), both(argc + 5), strong(argc + 6), a == b);
    return 0;
}
"#
    .replace("SECTION", section);
    let [src, other] = [("test.c", &*code), ("other.c", "int other = 7;")].map(|(name, code)| {
        let path = dir.0.join(name);
        fs::write(&path, code).unwrap();
        path
    });
    let exe = dir.0.join("test");
    // Clang has no aliases on Darwin.
    let ccs: &[&str] = if cfg!(target_os = "macos") {
        &[NATIVE]
    } else {
        &[CC, NATIVE]
    };
    for level in ["-O0", "-O1", "-O2", "-O3"] {
        for cc in ccs {
            compile(cc, level, &[&src], &exe);
            let want = (0, b"1 1 6 7 8 1\n".to_vec());
            assert_eq!(execute(&exe, &[]), want, "{cc} {level}");
            compile(cc, level, &[&src, &other], &exe);
            let want = (0, b"1 1 5 6 8 1\n".to_vec());
            assert_eq!(execute(&exe, &[]), want, "{cc} {level}");
        }
    }
    // Also if no other constant is there.
    let single = r#"
int x = 1;
extern int y __attribute__((weak, alias("x")));
int get(void) { return x; }
__attribute__((section("SECTION"))) int *const pointer = &y;
"#
    .replace("SECTION", section);
    let message = format!("conflicting read-only and writable data in section '{section}'");
    for constant in [code, single] {
        let mixed = format!("{constant} __attribute__((section(\"{section}\"))) int variable = 4;");
        if cfg!(not(target_os = "macos")) {
            both_refuse(&dir, &mixed);
        }
        check_limit(&dir, &mixed, &message);
    }
}

/// The forms of __builtin_offsetof, __builtin_nan and __builtin_fabs that only
/// a running program can compute are no constants.
#[test]
fn announced_builtins_in_constants() {
    let dir = Temp::new("constants");
    let record = "struct s { char k; int b[4]; };";
    for code in [
        "unsigned long f(int i) { static unsigned long n = __builtin_offsetof(struct s, b[i]); return n; }",
        "int f(int i) { switch (i) { case __builtin_offsetof(struct s, b[i]): return 1; } return 0; }",
        "unsigned long f(double i) { return __builtin_offsetof(struct s, b[i]); }",
        "unsigned long f(int i) { return __builtin_offsetof(struct s, k[i]); }",
        "extern const char *t; double d = __builtin_nan(t);",
        "double f(struct s x) { return __builtin_nan(x); }",
        "extern double x; double d = __builtin_fabs(x);",
    ] {
        both_refuse(&dir, &format!("{record} {code}"));
    }
    let src = dir.0.join("test.c");
    let exe = dir.0.join("test");
    let code = r#"
struct s { char k; int b[4]; };
static const char word[] = "abc\0def";
static int length = __builtin_strlen(word), rest = __builtin_strlen(word + 4) + 1;
enum { OFFSET = __builtin_offsetof(struct s, b[2]), WHOLE = (int)__builtin_fabs(-2.0) };
_Static_assert(__builtin_offsetof(struct s, b[OFFSET - 11]) == 8, "");
static int signs = !!__builtin_signbit(-0.0) * 2 + !!__builtin_signbit(1.0);
int main(void) {
    return length != 3 || rest != 4 || OFFSET != 12 || WHOLE != 2 || signs != 2;
}
"#;
    fs::write(&src, code).unwrap();
    for level in LEVELS {
        compile(NATIVE, level, &[&src], &exe);
        assert_eq!(execute(&exe, &[]), (0, vec![]), "{level}");
    }
}

#[test]
fn string_literals_are_constants() {
    compare(&source("literals.c"), "literals", &[&[]]);
    let dir = Temp::new("literals-forms");
    let src = dir.0.join("forms.c");
    let obj = dir.0.join("forms.o");
    let context = r#"
        extern int variable; extern const char *pointer; static char array[4];
        static const char named[] = "named"; struct S { char a, b[3]; }; int function(void);
    "#;
    // GCC and Clang give these answers at every level outside of functions.
    let yes = [
        "\"x\"",
        "\"\"",
        "(\"a\" \"b\")",
        "(const char *)\"x\"",
        "(const void *)(char *)\"x\"",
        "&\"x\"",
        "&\"x\"[0]",
        "&*\"x\"",
        "*&\"x\"",
        "\"x\" + 0",
        "0 + \"x\"",
        "\"xy\" + 1 - 1",
        "(unsigned long)\"x\"",
        "(struct S *)\"abcd\"",
        "1 ? \"x\" : 0",
        "0 ? pointer : \"x\"",
        "_Generic(1, int: \"x\", default: 0)",
        "(_Bool)\"x\"",
        "!\"x\"",
        "\"x\" == 0",
        "\"x\" || variable",
        "__builtin_strlen(\"abc\")",
        "__builtin_strlen(\"abc\" + 1)",
        "__builtin_memcmp(\"a\", \"b\", 1)",
        "(void *)0",
        "(int *)16",
        "sizeof \"x\"",
        "1.5",
    ];
    let no = [
        "\"xy\" + 1",
        "&\"xy\"[1]",
        "\"xy\" + variable",
        "(int)(long)\"x\"",
        "(long)\"x\" + 1",
        "variable ? \"x\" : \"y\"",
        "((struct S *)\"abcd\")->b",
        "*(const char **)\"abcdefg\"",
        "(char[]){\"x\"}",
        "named",
        "&named[0]",
        "array",
        "pointer",
        "&variable",
        "&pointer",
        "function",
        "&function",
        "function()",
        "variable",
        "\"x\"[variable]",
    ];
    let mut code = format!("{context}\n");
    for (forms, answer) in [(&yes[..], 1), (&no[..], 0)] {
        for form in forms {
            code += &format!("_Static_assert(__builtin_constant_p({form}) == {answer}, \"\");\n");
        }
    }
    code += "void f(void) { static int n = 1 / !__builtin_constant_p(__func__); (void)n; }";
    fs::write(&src, code).unwrap();
    let run = |cc: &str, args: &[&str]| {
        let mut cmd = Command::new(cc);
        cmd.args(["-std=gnu11", "-c"])
            .args(args)
            .arg(&src)
            .arg("-o")
            .arg(&obj);
        let r = cmd.output().unwrap();
        assert!(
            r.status.success(),
            "{cmd:?}: {}",
            String::from_utf8_lossy(&r.stderr)
        );
    };
    for level in ["-O0", "-O1", "-O2", "-O3"] {
        run(CC, &["-w", level]);
        for target in [
            "aarch64-apple-darwin",
            "aarch64-unknown-linux-gnu",
            "x86_64-unknown-linux-gnu",
        ] {
            run(NATIVE, &["--target", target, level]);
        }
    }
    fs::remove_file(&obj).unwrap();
    // The value of an object, a part of an address and what lies outside of
    // a literal are not constant.
    for item in [
        "_Static_assert(__builtin_constant_p(\"xy\" + 1), \"\");",
        "_Static_assert(__builtin_constant_p(named), \"\");",
        "static void *p = (void *)pointer;",
        "static const void *p = pointer + 1;",
        "static long n = (long)pointer;",
        "static long n = (long)variable;",
        "static long n = (int)(long)&variable;",
        "static void *p = (void *)(long)(int)(long)&variable;",
        "static int n = (long)&variable;",
        "static long n = &variable - (int *)0;",
        "static char *p = (char *)(&variable - (int *)4);",
        "extern struct S *s; static char *p = s->b;",
        "extern struct S *s; static char *p = &s->b[1];",
        "static const char *p = variable ? \"x\" : \"y\";",
        "static int n = \"ab\"[4];",
        "static int n = \"ab\"[-1];",
        "static int n = \"ab\"[variable];",
        "static int n = __builtin_strlen(pointer);",
        "enum { E = __builtin_strlen(named + variable) };",
        "static int n = __builtin_constant_p(pointer) ? 1 : function();",
    ] {
        both_refuse(&dir, &format!("{context} {item}"));
    }
    // Other functions of the same name are called, not known.
    for (flag, code) in [
        (
            "-O2",
            "static unsigned long strlen(const char *s) { return *s; } enum { E = strlen(\"a\") };",
        ),
        (
            "-fno-builtin",
            "unsigned long strlen(const char *); enum { E = strlen(\"a\") };",
        ),
    ] {
        fs::write(&src, code).unwrap();
        let r = Command::new(NATIVE)
            .args([flag, "-c"])
            .arg(&src)
            .arg("-o")
            .arg(&obj)
            .output()
            .unwrap();
        assert_eq!(r.status.code(), Some(1), "{code}");
    }
}

#[test]
fn constant_conditions_leave_no_dead_calls() {
    use object::{Object, ObjectSymbol};
    let dir = Temp::new("dead-arms");
    let dead = r#"
        if (0) nowhere(); else if (1) n++; else nowhere();
        n += 1 ? 2 : nowhere();
        n += (0 && nowhere()) + (1 || nowhere());
        while (0) nowhere();
        for (; !__builtin_constant_p(1); nowhere()) nowhere();
        switch (__builtin_constant_p(1)) { case 0: nowhere(); break; case 1: n++; }
        switch (3) { case 1: nowhere(); default: n++; }
        if (0) { nowhere(); inside: n++; }
        if (n == 50) goto inside;
    "#;
    // The optimizer leaves the last two functions alone.
    let steps: String = (0..5000)
        .map(|i| format!("if (n == {i}) n += 3;\n"))
        .collect();
    let code = format!(
        "int nowhere(void); int again(void) __attribute__((returns_twice));
        int f(int n) {{ {dead} return n; }}
        int g(int n) {{ if (again()) return 1; {dead} return n; }}
        int h(int n) {{ {steps} {dead} return n; }}"
    );
    for target in [
        "x86_64-unknown-linux-gnu",
        "aarch64-unknown-linux-gnu",
        "aarch64-apple-darwin",
    ] {
        for level in ["-O0", "-O1", "-O2", "-O3"] {
            let bytes = object_with(&dir, &code, target, &[level]);
            let file = object::File::parse(&*bytes).unwrap();
            let undefined: Vec<_> = file
                .symbols()
                .filter(|s| s.is_undefined())
                .filter_map(|s| s.name().ok())
                .filter(|n| !n.is_empty())
                .map(|n| n.trim_start_matches('_'))
                .collect();
            assert_eq!(undefined, ["again"], "{target} {level}");
        }
    }
    // What is left out is still checked.
    for body in [
        "if (0) goto missing;",
        "0 ? ({ goto missing; 1; }) : 2;",
        "if (0) switch (n) { case 1: case 1:; }",
        "if (0) { twice: twice:; }",
    ] {
        both_refuse(&dir, &format!("void f(int n) {{ {body} }}"));
    }
}

/// A call that cannot be compiled is accepted where nothing reaches it. Should
/// that be wrong, it stops the program. The result is never a zero instead.
#[test]
fn a_dead_call_without_convention_is_a_trap() {
    let dir = Temp::new("dead-call");
    let code =
        "typedef float _Complex F; double g(F); void h(F); struct R { F v; }; int k(struct R);
        double f(double x) { return sizeof x == 8 ? x : g(x); }
        void v(double x) { 1 ? (void)0 : h(x); }
        int r(struct R *p, int n) { return 0 ? k(*p) : n; }";
    let src = dir.0.join("case.c");
    let obj = dir.0.join("case.o");
    fs::write(&src, code).unwrap();
    for target in TARGETS {
        for level in ["-O0", "-O1", "-O3"] {
            let mut cmd = Command::new(NATIVE);
            cmd.args(["--target", target, "--dump-ir", level, "-c"]);
            let result = cmd.arg(&src).arg("-o").arg(&obj).output().unwrap();
            let dump = String::from_utf8(result.stderr).unwrap();
            assert!(result.status.success(), "{target} {level}: {dump}");
            // Without optimization, the arm is already gone.
            let traps = dump.matches("trap 0").count();
            let expected = if level == "-O0" { 0 } else { 3 };
            assert_eq!(traps, expected, "{target} {level}: {dump}");
            assert!(!dump.contains("call"), "{target} {level}: {dump}");
        }
    }
}

#[test]
fn prefetches_are_instructions_on_x86_64_and_arm64() {
    use object::{Object, ObjectSection, ObjectSymbol};
    let dir = Temp::new("prefetch");
    let code = r#"
        int *advance(int *);
        void f(int *p) {
            __builtin_prefetch(p);
            __builtin_prefetch(p, 0, 2);
            __builtin_prefetch(p, 0, 1);
            __builtin_prefetch(p, 1, 0);
            __builtin_prefetch(advance(p));
        }
    "#;
    for level in ["-O0", "-O1", "-O2", "-O3"] {
        let bytes = object_with(&dir, code, "x86_64-unknown-linux-gnu", &[level]);
        let file = object::File::parse(&*bytes).unwrap();
        let text = file.section_by_name(".text").unwrap().data().unwrap();
        // 0f 18 /1, /2, /3 and /0 with a register base.
        let hint = |n: u8| {
            text.windows(3)
                .filter(|w| w[..2] == [0x0f, 0x18] && w[2] >> 3 == n)
                .count()
        };
        assert_eq!(
            [hint(1), hint(2), hint(3), hint(0)],
            [2, 1, 1, 1],
            "{level}"
        );
        for target in [
            "x86_64-unknown-linux-gnu",
            "aarch64-unknown-linux-gnu",
            "aarch64-apple-darwin",
        ] {
            let bytes = object_with(&dir, code, target, &[level]);
            let file = object::File::parse(&*bytes).unwrap();
            if target.starts_with("aarch64") {
                let text = file.section_by_name(".text").unwrap().data().unwrap();
                let hints: Vec<_> = text
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&w| u32::from_le_bytes(w))
                    .filter(|&w| w & 0xfec0_0000 == 0xf880_0000)
                    .map(|w| w & 31)
                    .collect();
                assert_eq!(hints, [0, 2, 4, 17, 0], "{target} {level}");
            }
            let undefined: Vec<_> = file
                .symbols()
                .filter(|s| s.is_undefined())
                .filter_map(|s| s.name().ok())
                .filter(|n| !n.is_empty())
                .map(|n| n.trim_start_matches('_'))
                .collect();
            assert_eq!(undefined, ["advance"], "{target} {level}");
        }
    }
}

#[test]
fn prefetch_uses_a_scaled_address_and_evaluates_its_index_once() {
    use object::{Object, ObjectSection};
    let dir = Temp::new("indexed-hint");
    let code = "void hint(int *p, long i) { __builtin_prefetch(p+i); }";
    for level in ["-O2", "-O3"] {
        let bytes = object_with(&dir, code, "x86_64-unknown-linux-gnu", &[level]);
        let file = object::File::parse(&*bytes).unwrap();
        let text = file.section_by_name(".text").unwrap().data().unwrap();
        // PREFETCHT0 with ModRM selecting a SIB byte and a scale of four.
        assert!(
            text.windows(4)
                .any(|w| w[..3] == [0x0f, 0x18, 0x0c] && w[3] >> 6 == 2),
            "{level} {text:02x?}"
        );
    }
    let src = dir.0.join("index.c");
    fs::write(
        &src,
        r#"
        __attribute__((noinline)) int next(int *p, volatile int *i) {
            __builtin_prefetch(p + (*i)++);
            int *q = p + *i;
            __builtin_prefetch(q, 1, 0);
            return *q;
        }
        int main(void) {
            int a[] = {7, -1, 11, 42};
            if (next(a+1, a+1) || a[1] != 0) return 1;
            if (next(a+1, a+1) != 11 || a[1] != 1) return 2;
            return 0;
        }
        "#,
    )
    .unwrap();
    compare(&src, "hint-index", &[&[]]);
}

#[test]
fn unreachable_is_a_promise_and_trap_is_not() {
    let dir = Temp::new("unreachable");
    let traps = |code: &str, level: &str| {
        use object::{Object, ObjectSection};
        let bytes = object_with(&dir, code, "x86_64-unknown-linux-gnu", &[level]);
        let file = object::File::parse(&*bytes).unwrap();
        let text = file.section_by_name(".text").unwrap().data().unwrap();
        text.windows(2).any(|w| w == [0x0f, 0x0b])
    };
    let code = |stop: &str| format!("int f(int x) {{ if (x > 3) {stop}(); return x * 5; }}");
    for level in ["-O0", "-O1", "-O2", "-O3"] {
        assert!(traps(&code("__builtin_trap"), level), "{level}");
    }
    for level in ["-O2", "-O3"] {
        assert!(!traps(&code("__builtin_unreachable"), level), "{level}");
    }
}

#[test]
fn noreturn_calls_end_the_path() {
    use object::{Object, ObjectSection};
    compare(
        &source("noreturn.c"),
        "noreturn",
        &[
            &["0"],
            &["1"],
            &["2"],
            &["3"],
            &["4"],
            &["5"],
            &["6"],
            &["7"],
            &["8"],
            &["9"],
        ],
    );
    // The result of a function that returns may well point to one that doesn't.
    let input = source("noreturn-declarator.c");
    compare(&input, "noreturn-declarator", &[&["1"], &["3"], &["4"]]);
    let dir = Temp::new("noreturn-unit");
    for level in ["-O0", "-O1", "-O2", "-O3"] {
        let exe = dir.0.join("declarator");
        compile(NATIVE, level, &[&input], &exe);
        for (which, status, output) in [
            ("1", 11, "picked 1\ndie 11\n"),
            ("2", 12, "picked 2\ndie 12\n"),
            ("3", 13, "picked 3\ndie 13\n"),
            ("4", 7, "die 7\n"),
        ] {
            let expected = (status, output.as_bytes().to_vec());
            assert_eq!(execute(&exe, &[which]), expected, "{level} {which}");
        }
    }
    let code = |stop: &str| {
        format!(
            r#"
            {stop}
            void after(void);
            int use(int, int, int);
            int f(int a, int b, int c) {{
                if (a > 3) {{ stop(); after(); }}
                if (b > 3) {{ stop(); after(); }}
                if (c > 3) {{ stop(); after(); }}
                return use(a, b, c) + a + b + c;
            }}"#
        )
    };
    for target in ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu"] {
        for level in ["-O0", "-O1", "-O2", "-O3"] {
            let build = |stop| {
                let bytes = object_with(&dir, &code(stop), target, &[level]);
                let file = object::File::parse(&*bytes).unwrap();
                let size = file.section_by_name(".text").unwrap().size();
                (file.symbol_by_name("after").is_some(), size)
            };
            let (called, plain) = build("void stop(void);");
            assert!(called, "{target} {level}");
            for stop in [
                "void stop(void) __attribute__((noreturn));",
                "__attribute__((__noreturn__)) void stop(void);",
                "_Noreturn void stop(void);",
                "void stop(void); extern _Noreturn void stop(void);",
                "__attribute__((noreturn)) void (*stop(void))(int);",
                "_Noreturn void (*stop(void))(int);",
                "void (*stop(void))(int) __attribute__((noreturn));",
            ] {
                let (called, size) = build(stop);
                assert!(!called, "{target} {level} {stop}");
                // Nor does the path after the call leave copies behind.
                assert!(size < plain, "{target} {level} {stop}: {size} {plain}");
            }
            // These return a pointer to a function that doesn't.
            for stop in [
                "void (__attribute__((noreturn)) *stop(void))(int);",
                "void (* __attribute__((noreturn)) stop(void))(int);",
                "void (__attribute__((noreturn)) *stop(void))(int); void (*stop(void))(int);",
            ] {
                assert_eq!(build(stop), (true, plain), "{target} {level} {stop}");
            }
        }
    }
}

/// The functions that a link keeps for each global symbol of an object, with
/// section garbage collection: all those of the sections it reaches.
fn kept_by_each_root(bytes: &[u8]) -> std::collections::BTreeMap<String, Vec<String>> {
    use object::{Object, ObjectSection, ObjectSymbol, RelocationTarget, SymbolKind};
    let file = object::File::parse(bytes).unwrap();
    let mut refs = std::collections::HashMap::new();
    let mut funcs = std::collections::HashMap::<_, Vec<String>>::new();
    for section in file.sections() {
        let targets: Vec<_> = section
            .relocations()
            .filter_map(|(_, r)| match r.target() {
                RelocationTarget::Symbol(s) => file.symbol_by_index(s).unwrap().section_index(),
                _ => None,
            })
            .collect();
        refs.insert(section.index(), targets);
    }
    for sym in file.symbols().filter(|s| s.kind() == SymbolKind::Text) {
        if let Some(section) = sym.section_index() {
            let name = sym.name().unwrap().to_string();
            funcs.entry(section).or_default().push(name);
        }
    }
    let mut kept = std::collections::BTreeMap::new();
    for root in file.symbols().filter(|s| s.is_global()) {
        let Some(section) = root.section_index() else {
            continue;
        };
        let mut seen = std::collections::HashSet::from([section]);
        let mut pending = vec![section];
        while let Some(section) = pending.pop() {
            pending.extend(refs[&section].iter().filter(|&&s| seen.insert(s)));
        }
        let mut names: Vec<String> = seen
            .iter()
            .flat_map(|s| funcs.get(s).into_iter().flatten().cloned())
            .collect();
        names.sort();
        kept.insert(root.name().unwrap().to_string(), names);
    }
    kept
}

#[test]
fn a_link_drops_the_same_code_with_fewer_sections() {
    use object::{Object, ObjectSymbol};
    let dir = Temp::new("section-groups");
    let unit = r#"
        #define KEEP __attribute__((noinline))
        int external(int);
        typedef int (*op)(int);
        KEEP static int alone(int x) { return external(x) + 1; }
        KEEP static int shared(int x) { return external(x) + 2; }
        KEEP static int ping(int x);
        KEEP static int pong(int x) { return x ? ping(x - 1) : external(3); }
        KEEP static int ping(int x) { return x ? pong(x - 1) : external(4); }
        KEEP static int in_table(int x) { return external(x) + 5; }
        KEEP static int in_both(int x) { return external(x) + 6; }
        static const op table[] = { in_table, in_both };
        static op writable[] = { in_both, alone };
        op exported[] = { shared, in_both };
        int one(int x) { return alone(x) + shared(x); }
        int two(int x) { return shared(x) + ping(x); }
        int three(int i, int x) { return table[i & 1](x); }
        int four(int i, int x) { op f = writable[i & 1]; writable[0] = 0; return f(x); }
        int five(int i) {
            switch (i) {
            case 0: return external(9); case 1: return external(8) * 3;
            case 2: return external(7) + i; case 3: return external(6) - i;
            case 4: return external(5) ^ i; case 5: return external(4) | 64;
            case 6: return external(3) & 31; case 7: return alone(i);
            }
            return 0;
        }
        int six(int x) { return five(x) + 1; }
        int unused(int x) { return x; }
    "#;
    let files = ["control.c", "arithmetic.c", "dispatch.c", "literals.c"];
    let mut units = vec![unit.to_string()];
    units.extend(files.map(|f| fs::read_to_string(source(f)).unwrap()));
    let include = format!("-I{}", source("").display());
    let count = |bytes: &[u8]| {
        let file = object::File::parse(bytes).unwrap();
        file.sections().count()
    };
    for code in &units {
        for target in ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu"] {
            for level in ["-O0", "-O2", "-O3"] {
                let build = |flags: &[&str]| {
                    let common = [level, &include, "-DFLAG=42"];
                    object_with(&dir, code, target, &[&common, flags].concat())
                };
                let what = format!("{target} {level} {}", &code[..80]);
                let groups = build(&[]);
                let each = build(&["-ffunction-sections"]);
                let kept = kept_by_each_root(&groups);
                assert!(!kept.is_empty(), "{what}");
                // The common section only holds what is smaller than the
                // header of a section, and keeps nothing else.
                let file = object::File::parse(&*groups).unwrap();
                let small: std::collections::HashSet<_> = file
                    .symbols()
                    .filter(|s| s.kind() == object::SymbolKind::Text && s.size() <= 64)
                    .map(|s| s.name().unwrap().to_string())
                    .collect();
                let precise = kept_by_each_root(&each);
                assert!(kept.keys().eq(precise.keys()), "{what}");
                for (root, names) in &kept {
                    let exact = &precise[root];
                    assert!(exact.iter().all(|n| names.contains(n)), "{what} {root}");
                    for n in names.iter().filter(|n| !exact.contains(n)) {
                        assert!(small.contains(n), "{what} {root} keeps {n}");
                    }
                }
                assert!(count(&groups) <= count(&each), "{what}");
            }
        }
    }
    // What the sections of each symbol are for: a caller does not keep the
    // functions that it does not reach.
    for level in ["-O0", "-O2"] {
        let bytes = object_with(&dir, unit, "x86_64-unknown-linux-gnu", &[level]);
        let kept = kept_by_each_root(&bytes);
        assert_eq!(kept["one"], ["alone", "one", "shared"], "{level}");
        assert_eq!(kept["two"], ["ping", "pong", "shared", "two"], "{level}");
        assert_eq!(kept["three"], ["in_both", "in_table", "three"], "{level}");
        assert_eq!(kept["four"], ["alone", "four", "in_both"], "{level}");
        assert_eq!(kept["five"], ["alone", "five"], "{level}");
        assert_eq!(kept["exported"], ["in_both", "shared"], "{level}");
        assert_eq!(kept["unused"], ["unused"], "{level}");
    }
}

#[test]
fn definitions_that_keep_nothing_else_need_no_section() {
    use object::{Object, ObjectSection, ObjectSymbol};
    let dir = Temp::new("negligible-sections");
    let unit = r#"
        int external(int);
        extern int elsewhere;
        static int counter;
        int leaf(int x) { return x + 1; }
        int get(void) { return counter; }
        void set(int x) { counter = x; }
        const char *const names[] = { "zero", "one" };
        const char *const *const lists[] = { names, names + 1 };
        const char *name(int i) { return lists[i][0]; }
        int calls(int x) { return external(x); }
        int reads(void) { return elsewhere; }
        int (*const entry[])(int) = { calls };
        int big(int *p) { for (int i = 0; i < 64; i++) p[i] = p[i] * i ^ p[i + 3] % 7; return p[9] / 3 + p[8] % 11; }
        __attribute__((used)) static int kept(int x) { return x * 3; }
    "#;
    for target in ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu"] {
        for level in ["-O1", "-O2"] {
            let bytes = object_with(&dir, unit, target, &[level]);
            let file = object::File::parse(&*bytes).unwrap();
            let section = |name: &str| {
                let symbol = file.symbols().find(|s| s.name() == Ok(name)).unwrap();
                symbol.section_index().unwrap()
            };
            let common = section("leaf");
            for name in ["get", "set", "name"] {
                assert_eq!(section(name), common, "{target} {level} {name}");
            }
            assert_eq!(section("names"), section("lists"), "{target} {level}");
            let mut own = vec![common];
            for name in ["calls", "reads", "big", "kept"] {
                assert!(!own.contains(&section(name)), "{target} {level} {name}");
                own.push(section(name));
            }
            assert_ne!(section("entry"), section("names"), "{target} {level}");
            // What stays there keeps no other code alive.
            for (_, r) in file.section_by_index(common).unwrap().relocations() {
                let object::RelocationTarget::Symbol(s) = r.target() else {
                    continue;
                };
                let s = file.symbol_by_index(s).unwrap();
                let s = s.section_index().unwrap();
                assert!(!own[1..].contains(&s), "{target} {level}");
            }
        }
    }
}

#[test]
fn functions_that_call_each_other_share_a_section() {
    use object::{Object, ObjectSymbol};
    let dir = Temp::new("cycle-sections");
    let mut unit = String::from("int external(int);\n");
    for i in 0..40 {
        unit += &format!("__attribute__((noinline)) int f{i}(int);\n");
    }
    for i in 0..40 {
        let next = (i + 1) % 40;
        unit += &format!(
            "int f{i}(int x) {{ return x ? f{next}(x - 1) * {i} + external(x) : {i}; }}\n"
        );
    }
    unit += "int entry(int x) { return f7(x) ^ external(7); }\n";
    for level in ["-O0", "-O2"] {
        let bytes = object_with(&dir, &unit, "x86_64-unknown-linux-gnu", &[level]);
        let file = object::File::parse(&*bytes).unwrap();
        let symbol = |name: &str| {
            let symbol = file.symbols().find(|s| s.name() == Ok(name)).unwrap();
            symbol.section_index().unwrap()
        };
        assert_ne!(symbol("f0"), symbol("entry"), "{level}");
        for i in 1..40 {
            assert_eq!(symbol("f0"), symbol(&format!("f{i}")), "{level} f{i}");
        }
        let kept = kept_by_each_root(&bytes);
        assert_eq!((kept["f0"].len(), kept["entry"].len()), (40, 41), "{level}");
    }
}

// ELF counts sections past 65,279 in the first header.
#[test]
fn an_object_can_have_more_sections_than_its_header_counts() {
    use object::{Object, ObjectSection};
    let dir = Temp::new("many-sections");
    let mut unit = String::from("extern int e;\n");
    for i in 0..33_000 {
        unit += &format!("int f{i}(void){{return e+{i};}}\n");
    }
    // Linux also links and runs this ELF object with the host toolchain.
    let target = if cfg!(target_arch = "aarch64") {
        "aarch64-unknown-linux-gnu"
    } else {
        "x86_64-unknown-linux-gnu"
    };
    let bytes = object_with(&dir, &unit, target, &["-O1"]);
    assert_eq!(bytes[60..62], [0, 0], "e_shnum");
    let file = object::File::parse(&*bytes).unwrap();
    assert!(file.sections().count() > 65_279);
    let text = file
        .sections()
        .filter(|s| s.name() == Ok(".text") && s.size() > 0);
    assert_eq!(text.count(), 33_000);
    #[cfg(target_os = "linux")]
    {
        let (obj, main, exe) = (dir.0.join("many.o"), dir.0.join("m.c"), dir.0.join("many"));
        fs::write(&obj, &bytes).unwrap();
        let code = "int e = 5; int f0(void); int f32999(void);\n\
                    int main(void) { return f0() + f32999() != 33009; }\n";
        fs::write(&main, code).unwrap();
        let mut linkers = vec!["-fuse-ld=bfd"];
        if Command::new("ld.lld").arg("--version").output().is_ok() {
            linkers.push("-fuse-ld=lld");
        }
        for linker in linkers {
            let mut link = Command::new(CC);
            link.args([linker, "-Wl,--gc-sections", "-o"])
                .args([&exe, &main, &obj]);
            let r = link.output().unwrap();
            assert!(
                r.status.success(),
                "{linker}: {}",
                String::from_utf8_lossy(&r.stderr)
            );
            assert_eq!(execute(&exe, &[]), (0, vec![]), "{linker}");
            let linked = fs::read(&exe).unwrap();
            let file = object::File::parse(&*linked).unwrap();
            let names = file.symbols().filter(|s| {
                object::ObjectSymbol::name(s)
                    .is_ok_and(|n| n.starts_with('f') && n[1..].parse::<u32>().is_ok())
            });
            assert_eq!(names.count(), 2, "{linker}");
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn a_link_keeps_used_functions_and_drops_the_others() {
    use object::{Object, ObjectSymbol};
    let dir = Temp::new("used-functions");
    let src = dir.0.join("main.c");
    let (obj, exe) = (dir.0.join("main.o"), dir.0.join("main"));
    fs::write(
        &src,
        r#"
        int puts(const char *);
        __attribute__((noinline)) static int helper(int x) { return puts("no") + x; }
        int dropped(int x) { return helper(x); }
        __attribute__((used)) static int kept(int x) { return x * 3; }
        __attribute__((constructor)) static void start(void) { puts("start"); }
        int main(void) { return puts("main") < 0; }
        "#,
    )
    .unwrap();
    for level in LEVELS {
        let mut compile = Command::new(NATIVE);
        compile.args([level, "-c", "-o"]).args([&obj, &src]);
        let mut link = Command::new(CC);
        link.args(["-Wl,--gc-sections", "-o"]).args([&exe, &obj]);
        for cmd in [&mut compile, &mut link] {
            let r = cmd.output().unwrap();
            assert!(
                r.status.success(),
                "{cmd:?}: {}",
                String::from_utf8_lossy(&r.stderr)
            );
        }
        let bytes = fs::read(&exe).unwrap();
        let file = object::File::parse(&*bytes).unwrap();
        let has = |name: &str| file.symbols().any(|s| s.name() == Ok(name));
        assert!(has("main") && has("kept") && has("start"), "{level}");
        assert!(!has("dropped") && !has("helper"), "{level}");
        assert_eq!(execute(&exe, &[]), (0, b"start\nmain\n".to_vec()));
    }
}

#[test]
fn code_that_nothing_reaches_adds_no_copies() {
    use object::{Object, ObjectSection};
    let dir = Temp::new("dead-code");
    // An interpreter that saves where to resume and leaves by `goto`. The
    // `break` after it runs never: an edge from there to the end of the
    // switch would give each variable a copy on the edges that do run.
    let mut code = String::from(
        "int f(int);\n#define CALL(n) { from = n; goto enter; L##n:; }\n\
         int g(int x, int r) {\n int a = f(0), b = f(1), c = f(2), d = f(3), from = 0;\n\
         enter: for (;;) { switch (f(x)) {\n",
    );
    for i in 0..12 {
        code += &format!(
            "case {i}: a += f(b); CALL({i}) if (r) {{ b = c; goto leave; }} c = f(d); goto leave; DEAD\n"
        );
    }
    code += "default: d++; break; }\n x = f(a + b + c + d); }\n\
             leave: if (f(a)) return a + b + c + d;\n switch (from) {\n";
    for i in 0..12 {
        code += &format!("case {i}: goto L{i};\n");
    }
    code += "}\n return d; }\n";
    for target in ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu"] {
        let size = |dead: &str| {
            let bytes = object_with(&dir, &code, target, &["-O0", dead]);
            let file = object::File::parse(&*bytes).unwrap();
            file.section_by_name(".text").unwrap().size()
        };
        let without = size("-DDEAD=");
        for dead in ["-DDEAD=break;", "-DDEAD=continue;", "-DDEAD=goto leave;"] {
            assert_eq!(size(dead), without, "{target} {dead}");
        }
    }
}

#[test]
fn a_setjmp_caller_does_not_stop_inlining_elsewhere() {
    use object::Object;
    let dir = Temp::new("setjmp-unit");
    let code = r#"
        int setjmp(void *);
        int fail(int);
        static int add(int a, int b) { return a + b; }
        static int retry(void *p, int x) { return setjmp(p) ? x : add(x, 1); }
        int guarded(void *p, int x) { return retry(p, x); }
        static int twice(int x) { return add(x, x) + fail(x); }
        int plain(int x) { return twice(x); }
    "#;
    for level in ["-O2", "-O3"] {
        for target in ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu"] {
            let bytes = object_with(&dir, code, target, &[level]);
            let file = object::File::parse(&*bytes).unwrap();
            assert!(file.symbol_by_name("twice").is_none(), "{target} {level}");
            assert!(file.symbol_by_name("guarded").is_some(), "{target} {level}");
            // The caller of setjmp stays in its own frame.
            assert!(file.symbol_by_name("retry").is_some(), "{target} {level}");
        }
    }
}

/// Compiles `code` for `target` and returns the object.
fn object_with(dir: &Temp, code: &str, target: &str, flags: &[&str]) -> Vec<u8> {
    let src = dir.0.join("flags.c");
    let obj = dir.0.join("flags.o");
    fs::write(&src, code).unwrap();
    let mut cmd = Command::new(NATIVE);
    cmd.env("FORGE_VERIFY_EACH_PASS", "1")
        .args(["--target", target])
        .args(flags)
        .arg("-c")
        .arg(&src)
        .arg("-o")
        .arg(&obj);
    let r = cmd.output().unwrap();
    assert!(
        r.status.success(),
        "{cmd:?}: {}",
        String::from_utf8_lossy(&r.stderr)
    );
    fs::read(obj).unwrap()
}

#[test]
fn const_objects_are_read_only_and_literals_have_no_symbol() {
    use object::{Object, ObjectSection, ObjectSymbol};
    let dir = Temp::new("const-data");
    let code = r#"
        extern const int elsewhere;
        const int table[4] = {1, 2, 3, 4};
        const int zeros[9];
        const char *const names[] = {"shared literal", "other", "shared literal"};
        const volatile int polled = 3;
        int counter = 1;
        const char *pointer = "shared literal";
        const char *text(int i) {
            static const short local[] = {5, 6, 7};
            return i ? names[local[i]] : "shared literal";
        }
        int main(void) { return table[0] + zeros[1] + polled + elsewhere; }
    "#;
    for target in [
        "x86_64-unknown-linux-gnu",
        "aarch64-unknown-linux-gnu",
        "aarch64-apple-darwin",
    ] {
        for level in ["-O0", "-O2", "-O3"] {
            let bytes = object_with(&dir, code, target, &[level]);
            let file = object::File::parse(&*bytes).unwrap();
            let elf = file.format() == object::BinaryFormat::Elf;
            let section = |name: &str| {
                let name = if elf { name.into() } else { format!("_{name}") };
                let sym = file.symbols().find(|s| s.name() == Ok(&name)).unwrap();
                let sec = file.section_by_index(sym.section_index().unwrap()).unwrap();
                sec.name().unwrap().to_string()
            };
            let (constant, relocated, data) = if elf {
                (".rodata", ".data.rel.ro", ".data")
            } else {
                ("__const", "__const", "__data")
            };
            for (name, want) in [
                ("table", constant),
                ("zeros", constant),
                ("names", relocated),
                ("polled", data),
                ("counter", data),
                ("pointer", data),
            ] {
                assert_eq!(section(name), want, "{target} {level} {name}");
            }
            assert!(
                !file
                    .symbols()
                    .any(|s| elf && s.name().is_ok_and(|n| n.contains("__forge"))),
                "{target} {level}"
            );
            let text = b"shared literal\0";
            let copies: usize = file
                .sections()
                .filter_map(|s| s.data().ok())
                .map(|d| d.windows(text.len()).filter(|w| w == text).count())
                .sum();
            assert_eq!(copies, 1, "{target} {level}");
        }
    }
}

#[test]
fn section_and_frame_pointer_flags() {
    use object::{Object, ObjectSection, ObjectSymbol};
    let dir = Temp::new("codegen-flags");
    let code = r#"
        int one = 1, two = 2;
        int leaf(int x) { return x * 3; }
        int other(int x) { return leaf(x) + 1; }
        int external(int);
        int calls(int x) { return external(x) + 1; }
    "#;
    let linux = "x86_64-unknown-linux-gnu";
    let names = |flags: &[&str]| -> Vec<String> {
        let bytes = object_with(&dir, code, linux, flags);
        let file = object::File::parse(&*bytes).unwrap();
        file.sections()
            .filter_map(|s| s.name().ok().map(String::from))
            .filter(|n| n.starts_with(".text") || n.starts_with(".data"))
            .collect()
    };
    for level in ["-O0", "-O2"] {
        assert_eq!(
            names(&[level, "-fno-function-sections"]),
            [".text", ".data"],
            "{level}"
        );
        // `calls` keeps something of another file. The others do not, and
        // are smaller than what a section takes.
        assert_eq!(names(&[level]), [".text", ".text", ".data"], "{level}");
        assert_eq!(
            names(&[level, "-ffunction-sections", "-fno-function-sections"]),
            [".text", ".data"],
            "{level}"
        );
        for flag in ["-ffunction-sections", "-fdata-sections"] {
            assert_eq!(
                names(&[level, flag]),
                [
                    ".text.leaf",
                    ".text.other",
                    ".text.calls",
                    ".data.one",
                    ".data.two"
                ],
                "{level} {flag}"
            );
        }
    }
    let framed = |flags: &[&str]| {
        let bytes = object_with(&dir, code, linux, flags);
        let file = object::File::parse(&*bytes).unwrap();
        let sym = file.symbol_by_name("calls").unwrap();
        let text = file.section_by_index(sym.section_index().unwrap());
        let text = text.unwrap().data().unwrap();
        // push rbp
        text[sym.address() as usize] == 0x55
    };
    assert!(!framed(&["-O2"]));
    assert!(!framed(&["-O2", "-fomit-frame-pointer"]));
    assert!(framed(&["-O2", "-fno-omit-frame-pointer"]));
}

#[test]
fn declarators_and_portable_extensions() {
    compare(&source("declarators.c"), "declarators", &[&[]]);
    compare(&source("portable.c"), "portable", &[&[]]);
}

#[test]
fn local_forward_call_inlines_with_promotions() {
    use object::{Object, ObjectSymbol};
    let d = Temp::new("forward-inline");
    for level in ["-O1", "-O2", "-O3"] {
        let o = cross_object(
            &d,
            r#"
            static int forward();
            static int retained() __attribute__((noinline));
            int use(int x) { return forward(x,2.0f) + retained(x,2.0f); }
            static int forward(int x, double n) { return x+(int)n; }
            static int retained(int x, double n) { return x-(int)n; }
        "#,
            "x86_64-unknown-linux-gnu",
            level,
        );
        let file = object::File::parse(&*o).unwrap();
        let has = |name| file.symbols().any(|s| s.name() == Ok(name));
        assert!(!has("forward"), "{level}");
        assert!(has("retained"), "{level}");
    }
}

#[test]
fn branching_always_inline_in_wide_dispatch() {
    use object::{Object, ObjectSymbol};
    use std::fmt::Write;
    let dir = Temp::new("wide-dispatch");
    let mut code = String::from(
        "extern unsigned slow(unsigned);
         static inline __attribute__((always_inline)) unsigned step(unsigned x, unsigned y) {
             if (x < y) return slow(x+y);
             if (x > 65535) return slow(x-y);
             return x^y;
         }
         unsigned vm(unsigned op, unsigned x) { switch(op) {",
    );
    for i in 1..=96 {
        writeln!(code, "case {i}: return step(step(x,{i}),{});", i + 1024).unwrap();
    }
    code.push_str("default: return x; } }");
    for level in ["-O1", "-O2", "-O3"] {
        let o = cross_object(&dir, &code, "x86_64-unknown-linux-gnu", level);
        let file = object::File::parse(&*o).unwrap();
        assert!(file.symbols().any(|s| s.name() == Ok("slow")));
        assert!(!file.symbols().any(|s| s.name() == Ok("step")), "{level}");
    }
}

#[test]
fn large_immutable_label_table() {
    let dir = Temp::new("label-table");
    let src = dir.0.join("table.c");
    let exe = dir.0.join("table");
    fs::write(
        &src,
        r#"
        int dispatch(unsigned i) {
            static void *const labels[] = { &&outside, [1 ... 299998] = &&inside, &&outside };
            goto *labels[i];
        inside: return 1;
        outside: return 0;
        }
        int main(void) {
            return dispatch(0) || !dispatch(1) || !dispatch(299998) || dispatch(299999);
        }
    "#,
    )
    .unwrap();
    compile(NATIVE, "-O3", &[&src], &exe);
    assert_eq!(execute(&exe, &[]).0, 0);
}

#[test]
fn long_label_runs_preserve_the_selector() {
    let dir = Temp::new("label-runs");
    let src = dir.0.join("runs.c");
    let exe = dir.0.join("runs");
    fs::write(
        &src,
        r#"
        int dispatch(unsigned i) {
            static void *const labels[] = {
                [0 ... 59999] = &&a, [60000 ... 119999] = &&b,
                [120000 ... 179999] = &&c, [180000 ... 239999] = &&d,
                [240000 ... 299999] = &&e
            };
            goto *labels[i];
        a: return i + 1;
        b: return i + 2;
        c: return i + 3;
        d: return i + 4;
        e: return i + 5;
        }
        int main(void) {
            for (unsigned i = 0; i < 300000; ++i)
                if (dispatch(i) != i + i / 60000 + 1) return 1;
            return 0;
        }
    "#,
    )
    .unwrap();
    for level in ["-O2", "-O3"] {
        compile(NATIVE, level, &[&src], &exe);
        assert_eq!(execute(&exe, &[]).0, 0);
    }
}

#[test]
fn branching_always_inline_chain_stays_bounded() {
    use std::fmt::Write;
    let d = Temp::new("branch-chain");
    let mut code = String::from(
        "#define F static inline __attribute__((always_inline)) unsigned\nF h0(unsigned x){return x&1?x*3+1:x/2;}\n",
    );
    for i in 1..=100 {
        let j = i - 1;
        writeln!(
            code,
            "F h{i}(unsigned x){{if(x=={i})return x+1;return h{j}(h{j}(x));}}"
        )
        .unwrap();
    }
    code.push_str("unsigned entry(unsigned x){return h100(x);}");
    for level in ["-O0", "-O1", "-O2", "-O3"] {
        let o = cross_object(&d, &code, "x86_64-unknown-linux-gnu", level);
        assert!(o.len() < 2 * 1024 * 1024, "{level}: {} bytes", o.len());
    }
}

#[test]
fn range_initializer_evaluates_once() {
    let d = Temp::new("range-eval");
    let src = d.0.join("range.c");
    fs::write(&src,"int main(void){int i=7; int a[]={[1 ... 5]=i++,[3]=9,4}; return i!=8||a[1]!=7||a[3]!=9||a[4]!=4||a[5]!=7;}").unwrap();
    for level in LEVELS {
        let exe = d.0.join("range");
        compile(NATIVE, level, &[&src], &exe);
        assert_eq!(execute(&exe, &[]).0, 0);
    }
}

#[test]
fn standard_copy_calls_require_matching_imports() {
    let dir = Temp::new("copy-declarations");
    let source = dir.0.join("copy.c");
    let run = |code: &str, flags: &[&str]| {
        fs::write(&source, code).unwrap();
        let r = Command::new(NATIVE)
            .args(["-c", "--dump-ir"])
            .args(flags)
            .arg(&source)
            .arg("-o")
            .arg(dir.0.join("copy.o"))
            .env("FORGE_VERIFY_EACH_PASS", "1")
            .output()
            .unwrap();
        let ir = String::from_utf8_lossy(&r.stderr).into_owned();
        assert!(r.status.success(), "{ir}");
        ir
    };
    let code = "void *memcpy(void *,const void *,unsigned long);
                void *f(void *p, const void *q){return memcpy(p,q,4);}";
    let fill = "void *memset(void *,int,unsigned long);
                void *f(void *p, int v){return memset(p,v,4);}";
    for level in ["-O1", "-O2", "-O3"] {
        assert!(!run(code, &[level]).contains("call @memcpy"), "{level}");
        assert!(!run(fill, &[level]).contains("call @memset"), "{level}");
    }
    for level in ["-O0", "-O3"] {
        assert!(run(code, &[level, "-fno-builtin"]).contains("call @memcpy"));
        assert!(run(fill, &[level, "-fno-builtin"]).contains("call @memset"));
    }
    assert!(
        run(
            &format!("{code} void *memcpy(void *p,const void *q,unsigned long n){{return p;}}"),
            &["-O3"]
        )
        .contains("call @memcpy")
    );
    assert!(
        run(
            "int memcpy(int x); int f(void){return memcpy(4);}",
            &["-O3"]
        )
        .contains("call @memcpy")
    );
}

#[test]
fn expected_reductions_still_vectorize() {
    let dir = Temp::new("expect-reduce");
    let src = dir.0.join("reduce.c");
    for update in [
        "if (__builtin_expect(p[i] > 0xf0000000u, 0)) m += p[i];",
        "if (__builtin_expect(p[i] == 7, 0)) m++;",
    ] {
        fs::write(
            &src,
            format!(
                "unsigned reduce(const unsigned *p, int n) {{
                unsigned m = 0;
                for (int i = 0; i < n; ++i) {update}
                return m;
            }}"
            ),
        )
        .unwrap();
        for target in [
            "aarch64-apple-darwin",
            "aarch64-unknown-linux-gnu",
            "x86_64-unknown-linux-gnu",
        ] {
            let r = Command::new(NATIVE)
                .args(["--target", target, "-O3", "-c"])
                .arg(&src)
                .arg("-o")
                .arg(dir.0.join("reduce.o"))
                .env("FORGE_VERIFY_EACH_PASS", "1")
                .env("FORGE_PRINT_AFTER", "loop_vectorize")
                .output()
                .unwrap();
            let ir = String::from_utf8_lossy(&r.stderr);
            assert!(
                r.status.success()
                    && (ir.contains("vreduce_iadd.i32x4")
                        || (ir.contains("vicmp.i32x4") && ir.contains("vbitmask.i32x4"))),
                "{target} {update}\n{ir}"
            );
        }
    }
}

#[test]
fn expectations_only_bias_private_arms_at_o3() {
    let dir = Temp::new("expect-layout");
    let src = dir.0.join("expect.c");
    for (body, hints) in [
        ("if (__builtin_expect(x, 0)) return 1; return 2;", 1),
        ("if (__builtin_expect(x, 1)) return 1; return 2;", 0),
        ("return __builtin_expect(x, 1) ? 1 : 2;", 1),
        ("return __builtin_expect(x, y) ? 1 : 2;", 0),
        (
            "return __builtin_expect(x, __builtin_expect(1, y)) ? 1 : 2;",
            0,
        ),
    ] {
        fs::write(&src, format!("int f(int x, int y) {{ {body} }}")).unwrap();
        for level in ["-O2", "-O3"] {
            let r = Command::new(NATIVE)
                .args([level, "-c", "--dump-ir"])
                .arg(&src)
                .arg("-o")
                .arg(dir.0.join("expect.o"))
                .output()
                .unwrap();
            let ir = String::from_utf8_lossy(&r.stderr);
            assert!(r.status.success() && !ir.contains(" cold"), "{body}\n{ir}");
            assert_eq!(
                ir.matches(" aside").count(),
                if level == "-O3" { hints } else { 0 },
                "{level} {body}\n{ir}"
            );
        }
    }
}

#[test]
fn expect_evaluates_runtime_argument_even_for_constant_result() {
    // Some reference compilers fold the entire expression when the first
    // argument is constant. Check our evaluation rule directly.
    let dir = Temp::new("expect-effects");
    let src = dir.0.join("effects.c");
    fs::write(
        &src,
        r#"
        int main(void) {
            volatile int calls = 0;
            if (__builtin_expect(0, calls++) || calls != 1) return 1;
            if (!__builtin_expect(1, __builtin_expect(2, ++calls)) || calls != 2) return 2;
            if (sizeof(__builtin_expect(3, ++calls)) != sizeof(long)) return 3;
            if (calls != 2 || __builtin_expect(1, calls = 9) != 1 || calls != 9) return 4;
            if (__builtin_expect(1, 0 && ++calls) != 1 || calls != 9) return 5;
            return __builtin_expect(1, calls && ++calls) != 1 || calls != 10;
        }
    "#,
    )
    .unwrap();
    let exe = dir.0.join("effects");
    for level in ["-O0", "-O1", "-O2", "-O3"] {
        compile(NATIVE, level, &[&src], &exe);
        assert_eq!(execute(&exe, &[]).0, 0, "{level}");
    }
}

#[test]
fn expect_rejects_nonconstant_values_and_observable_hints() {
    let dir = Temp::new("expect-invalid");
    let src = dir.0.join("bad.c");
    let obj = dir.0.join("bad.o");
    let reject = |cc: &str, item: &str| {
        let code = format!(
            "int x, y, f(void); volatile int v; _Atomic(int) a; struct Pair {{int i;}} s; {item}"
        );
        fs::write(&src, &code).unwrap();
        let r = Command::new(cc)
            .args(["-std=c11", "-c"])
            .arg(&src)
            .arg("-o")
            .arg(&obj)
            .output()
            .unwrap();
        assert_eq!(r.status.code(), Some(1), "{cc} {code}\n{r:?}");
        assert!(!obj.exists() && !r.stderr.is_empty());
    };
    for item in [
        "enum { A = __builtin_expect(x, y) };",
        "enum { A = __builtin_expect(x++, y) };",
        "enum { A = __builtin_expect(1/0, y) };",
        "enum { A = __builtin_expect(1, s) };",
        "enum { A = __builtin_expect(1, missing) };",
        "int bound[__builtin_expect(f(), y)];",
        "struct S { unsigned b : __builtin_expect(v, y); };",
        "_Static_assert(__builtin_expect(x, y), \"not constant\");",
        "int g(int k) { switch(k) { case __builtin_expect(k, y): return 1; } return 0; }",
        "static int n = __builtin_expect(x, y);",
        "static void *p = (void *)__builtin_expect(x, y);",
    ] {
        reject(CC, item);
        reject(NATIVE, item);
    }

    // GCC and Clang can fold away even observable hints. Forge deliberately
    // refuses those in required constants, and keeps checking arithmetic.
    for expr in [
        "__builtin_expect(1, v)",
        "__builtin_expect(1, (long)(v & 1))",
        "__builtin_expect(1, a)",
        "__builtin_expect(1, x++)",
        "__builtin_expect(1, x = 2)",
        "__builtin_expect(1, f())",
        "__builtin_expect(1, x && f())",
        "__builtin_expect(1, y ? v : 2)",
        "__builtin_expect(1, __builtin_expect(2, ++x))",
        "__builtin_expect(__builtin_expect(2, v), y)",
        "__builtin_expect(1, 1/0)",
        "__builtin_expect(1 << 32, y)",
        "__builtin_expect(2147483647 + 1, y)",
        "__builtin_expect(1, y) << 64",
        "__builtin_expect(1e100, y)",
    ] {
        reject(NATIVE, &format!("enum {{ A = {expr} }};"));
    }
    reject(NATIVE, "static long n = __builtin_expect(1, x++);");
    reject(
        NATIVE,
        "volatile struct Pair t; enum { A = __builtin_expect(1, t.i) };",
    );
    reject(
        NATIVE,
        "struct Pair make(void); enum { A = __builtin_expect(1, make().i) };",
    );
    reject(NATIVE, "static int *p = (int *)__builtin_expect(0, v);");
    reject(
        NATIVE,
        "void g(void) { enum { A = __builtin_expect((long)&&L, y) }; L: return; }",
    );
}

/// C reads the integers of a file byte by byte: the module says that these
/// loads may be joined, and they are at every level of the optimizer.
#[test]
fn bytes_side_by_side_are_read_at_once() {
    use object::{Object, ObjectSection, ObjectSymbol};
    let dir = Temp::new("words");
    let src = source("words.c");
    let exe = dir.0.join("words");
    let code = fs::read_to_string(&src).unwrap();
    for level in ["-O0", "-O1", "-O2", "-O3"] {
        compile(NATIVE, level, &[&src], &exe);
        assert_eq!(execute(&exe, &[]).0, 0, "{level}");
        if level == "-O0" {
            continue;
        }
        let body = |target: &str, name: &str| {
            let bytes = object_with(&dir, &code, target, &[level]);
            let file = object::File::parse(&*bytes).unwrap();
            let f = file.symbol_by_name(name).unwrap();
            let text = file.section_by_index(f.section_index().unwrap()).unwrap();
            let at = (f.address() - text.address()) as usize;
            text.data().unwrap()[at..at + f.size() as usize].to_vec()
        };
        // The sizes of the loads into a general register, and how many.
        let loads = |name: &str| {
            let code = body("aarch64-unknown-linux-gnu", name);
            let mut sizes = [0; 4];
            for &w in code.as_chunks().0 {
                let w = u32::from_le_bytes(w);
                if matches!(w & 0x3bc0_0000, 0x3940_0000 | 0x3840_0000) {
                    sizes[(w >> 30) as usize] += 1;
                }
            }
            sizes
        };
        // movzx r32, byte [..]
        let byte_loads = |name: &str| {
            let code = body("x86_64-unknown-linux-gnu", name);
            code.windows(3)
                .filter(|w| w[..2] == [0x0f, 0xb6] && w[2] < 0xc0)
                .count()
        };
        for (name, sizes) in [
            ("le32", [0, 0, 1, 0]),
            ("be32", [0, 0, 1, 0]),
            ("le64", [0, 0, 0, 1]),
            ("be64", [0, 0, 0, 1]),
            ("reuse32", [1, 0, 1, 0]),
        ] {
            assert_eq!(loads(name), sizes, "{level} {name}");
            assert_eq!(byte_loads(name), sizes[0], "{level} {name}");
        }
        if level == "-O3" {
            assert_eq!((loads("loop32"), byte_loads("loop32")), ([0, 0, 1, 0], 0));
        }
        for name in ["volatile32", "written32", "fenced32", "shuffled32"] {
            assert_eq!(
                (loads(name), byte_loads(name)),
                ([4, 0, 0, 0], 4),
                "{level} {name}"
            );
        }
    }
}
#[test]
fn standard_versions_keywords_and_translation_phases() {
    let dir = Temp::new("standards");
    let exe = dir.0.join("standard");
    for (flag, version) in [
        ("c99", 199901),
        ("gnu11", 201112),
        ("c17", 201710),
        ("gnu18", 201710),
        ("c23", 202311),
        ("gnu2x", 202311),
    ] {
        let out = Command::new(NATIVE)
            .arg(format!("-std={flag}"))
            .arg(source("dialects.c"))
            .arg("-o")
            .arg(&exe)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{flag}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(
            execute(&exe, &[]),
            (0, format!("{version} 1\n").into_bytes())
        );
    }
    for args in [
        &["-std=c17"][..],
        &["-std=gnu11", "-trigraphs"],
        &["-std=c23", "-ftrigraphs"],
    ] {
        let out = Command::new(NATIVE)
            .args(args)
            .arg(source("trigraphs.c"))
            .arg("-o")
            .arg(&exe)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(execute(&exe, &[]), (0, b"123 6 -1\n".to_vec()));
    }
}

#[test]
fn gnu_read_modify_write_and_compare_exchange() {
    compare(&source("atomic_ops.c"), "atomic-ops", &[&[]]);
}

#[test]
fn gnu_atomic_flags_and_pointer_offsets() {
    compare_to(clang(), &source("atomic_flags.c"), "atomic-flags", &[&[]]);
}

#[test]
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn arm_bit_reversal_and_crc_intrinsics() {
    compare(&source("arm_ops.c"), "arm-ops", &[&[]]);
}

#[test]
fn signed_and_unsigned_int128() {
    let source = source("int128.c");
    compare(&source, "int128", &[&[], &["1"], &["2", "3", "4"]]);
    let dir = Temp::new("wide-objects");
    for target in ["aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu"] {
        for level in LEVELS {
            let out = Command::new(NATIVE)
                .env("FORGE_VERIFY_EACH_PASS", "1")
                .args(["--target", target, level, "-c"])
                .arg(&source)
                .arg("-o")
                .arg(dir.0.join("wide.o"))
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "{target} {level}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
}

#[test]
fn int128_call_boundaries_match_the_system_abi() {
    let dir = Temp::new("wide-abi");
    let callee = dir.0.join("callee.c");
    let caller = dir.0.join("caller.c");
    let a = dir.0.join("callee.o");
    let b = dir.0.join("caller.o");
    let exe = dir.0.join("mixed");
    fs::write(
        &callee,
        r#"
#include <stdarg.h>
typedef unsigned __int128 W;
struct pair { W word; };
W sum(int tag, W first, int count, ...) {
    va_list ap;
    va_start(ap, count);
    unsigned delta = va_arg(ap, unsigned);
    for (int i = 0; i < count; ++i) first += va_arg(ap, W);
    unsigned tail = va_arg(ap, unsigned);
    va_end(ap);
    return first + tag + delta + tail;
}
struct pair rotate(struct pair p, unsigned k) {
    p.word = (p.word >> k) | (p.word << (128 - k));
    return p;
}
"#,
    )
    .unwrap();
    fs::write(
        &caller,
        r#"
typedef unsigned __int128 W;
struct pair { W word; };
W sum(int, W, int, ...);
struct pair rotate(struct pair, unsigned);
int main(void) {
    W a = (W)3 << 99, b = ((W)15 << 64) + 71;
    W r = sum(7, a, 3, 5u, a, b, (W)17, 9u);
    struct pair p = { r };
    struct pair q = rotate(p, 64);
    return r != 2*a + b + 38 || q.word != ((r >> 64) | (r << 64));
}
"#,
    )
    .unwrap();
    for level in LEVELS {
        for (one, two) in [(CC, NATIVE), (NATIVE, CC)] {
            compile(one, level, &[&callee], &a);
            compile(two, level, &[&caller], &b);
            compile(CC, level, &[&a, &b], &exe);
            assert_eq!(execute(&exe, &[]), (0, vec![]), "{one} {two} {level}");
        }
    }
}

#[test]
fn arm64_widens_independent_columns_at_o2_and_o3() {
    let dir = Temp::new("columns");
    for target in ["aarch64-apple-darwin", "aarch64-unknown-linux-gnu"] {
        for level in ["-O2", "-O3"] {
            let r = Command::new(NATIVE)
                .args(["--target", target, level, "-c"])
                .arg(source("reduction.c"))
                .arg("-o")
                .arg(dir.0.join("columns.o"))
                .env("FORGE_VERIFY_EACH_PASS", "1")
                .env("FORGE_PRINT_AFTER", "ro_args")
                .output()
                .unwrap();
            let ir = String::from_utf8_lossy(&r.stderr);
            assert!(r.status.success(), "{ir}");
            assert!(ir.contains("splat.i32x4"), "{target} {level}");
        }
    }
}

#[test]
fn destructor_order_and_elf_sections() {
    let source = source("destructor.c");
    compare(&source, "destructors", &[&[]]);
    let dir = Temp::new("fini-sections");
    for target in ["aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu"] {
        let obj = dir.0.join("dtor.o");
        let out = Command::new(NATIVE)
            .args(["--target", target, "-O2", "-c"])
            .arg(&source)
            .arg("-o")
            .arg(&obj)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let bytes = fs::read(&obj).unwrap();
        for name in [".init_array.00107", ".fini_array.00107", ".fini_array\0"] {
            assert!(
                bytes.windows(name.len()).any(|s| s == name.as_bytes()),
                "{name:?}"
            );
        }
    }
}

#[test]
fn cleanup_edges_preserve_results_and_lifo_order() {
    compare(&source("cleanup.c"), "cleanup", &[&[]]);
}

#[test]
fn command_line_header_groups_and_language_selection() {
    let dir = Temp::new("include-groups");
    let path = &dir.0;
    for name in ["sys", "quote", "user"] {
        fs::create_dir(path.join(name)).unwrap();
    }
    for (name, text) in [
        (
            "user/chain.h",
            "#if !defined(__has_include_next) || !__has_include_next(<chain.h>)\n#error chain broken\n#endif\n#include_next <chain.h>\n#define FIRST 3\n",
        ),
        (
            "sys/chain.h",
            "#if __has_include_next(<chain.h>)\n#error extra file\n#endif\n#define SECOND 7\n",
        ),
        ("quote/chain.h", "#error angle include in quote directory\n"),
        ("quote/q.h", "#pragma once\n#define QUOTED 11\n"),
        ("user/q.h", "#error user directory before quote directory\n"),
        ("quote/force.h", "#define START 2\n"),
        (
            "sys/forced.h",
            "#if START != 2\n#error forced headers out of order\n#endif\n#define FORCED 21\n",
        ),
        (
            "input.txt",
            "#include <stdio.h>\n#include <chain.h>\n#include \"q.h\"\nint main(void){printf(\"%d\\n\", FIRST+SECOND+QUOTED+FORCED);}\n",
        ),
    ] {
        fs::write(path.join(name), text).unwrap();
    }
    for cc in [CC, NATIVE] {
        let o = Command::new(cc)
            .current_dir(path)
            .args([
                "-isystem",
                "sys",
                "-Iuser",
                "-iquotequote",
                "-include",
                "force.h",
                "-includeforced.h",
                "-x",
                "c",
                "input.txt",
                "-o",
                "run",
            ])
            .output()
            .unwrap();
        assert!(
            o.status.success(),
            "{cc}: {}",
            String::from_utf8_lossy(&o.stderr)
        );
        assert_eq!(execute(&path.join("run"), &[]), (0, b"42\n".to_vec()));
    }
}

#[test]
fn native_stdin_size_flags_and_stdout() {
    use std::io::Write;
    use std::process::Stdio;
    let dir = Temp::new("native-stdin");
    let code = b"#include <stdio.h>\nint main(void){\n#ifdef __OPTIMIZE_SIZE__\nputs(\"small\");\n#else\nputs(\"normal\");\n#endif\nreturn 0;}\n";
    for args in [
        ["-O2", "-Os"],
        ["-O3", "-Oz"],
        ["-Oz", "-Og"],
        ["-Os", "-O0"],
    ] {
        let mut results = vec![];
        for cc in [CC, NATIVE] {
            let mut child = Command::new(cc)
                .current_dir(&dir.0)
                .args(args)
                .args(["-xc", "-", "-o", "run"])
                .stdin(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap();
            child.stdin.take().unwrap().write_all(code).unwrap();
            let output = child.wait_with_output().unwrap();
            assert!(
                output.status.success(),
                "{cc} {args:?}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            results.push(execute(&dir.0.join("run"), &[]));
        }
        assert_eq!(results[0], results[1], "{args:?}");
    }
    let out = Command::new(NATIVE)
        .current_dir(&dir.0)
        .args(["-E", "-o", "-", "-DTEST=21", "-x", "c", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut child = out;
    child.stdin.take().unwrap().write_all(b"TEST\n").unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), "21");
    assert!(!dir.0.join("-").exists());
}

#[test]
fn arm_crc_assembly_with_tied_results() {
    compare(&source("crc-asm.c"), "crc-assembly", &[&[], &["x"]]);
}

#[test]
fn pragma_visibility_stack_and_explicit_attributes() {
    use object::{Object, ObjectSymbol, SymbolFlags, elf};
    compare(&source("visibility.c"), "pragma-visibility", &[&[]]);
    let dir = Temp::new("pragma-visibility-elf");
    let code = r#"
        #pragma GCC visibility push(hidden)
        int h = 2;
        __attribute__((visibility("default"))) int override(void) { return 7; }
        _Pragma("GCC visibility push(protected)")
        int prot(void) { return h; }
        _Pragma("GCC visibility pop")
        int hidden(void) { return prot(); }
        #pragma GCC visibility pop
        int visible(void) { return 9; }
    "#;
    for target in ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu"] {
        let bytes = object_with(&dir, code, target, &["-O2"]);
        let file = object::File::parse(&*bytes).unwrap();
        for (name, expected) in [
            ("h", elf::STV_HIDDEN),
            ("override", elf::STV_DEFAULT),
            ("prot", elf::STV_PROTECTED),
            ("hidden", elf::STV_HIDDEN),
            ("visible", elf::STV_DEFAULT),
        ] {
            let SymbolFlags::Elf { st_other, .. } = file
                .symbols()
                .find(|s| s.name() == Ok(name))
                .unwrap()
                .flags()
            else {
                unreachable!()
            };
            assert_eq!(st_other & 3, expected, "{target} {name}");
        }
    }
}

#[test]
fn c23_inferred_declarations_nullptr_and_bracket_attributes() {
    let dir = Temp::new("c23-inference");
    let exe = dir.0.join("program");
    for (name, want) in [
        ("c23_literals.c", "1 167 168 8 -1 20 19 -1\n"),
        ("c23_attrs.c", "8 7 42 0 0\n"),
    ] {
        for level in LEVELS {
            let out = Command::new(NATIVE)
                .args(["-std=c23", level])
                .arg(source(name))
                .arg("-o")
                .arg(&exe)
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "{name} {level}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            assert_eq!(execute(&exe, &[]), (0, want.as_bytes().to_vec()));
        }
    }
}

#[test]
fn variadic_stdio_and_symbol_attributes() {
    compare(&source("links.c"), "variadic-stdio", &[&[]]);
}

#[test]
fn simple_ternaries_use_registers_but_guards_still_protect_effects() {
    let dir = Temp::new("conditional");
    let src = dir.0.join("conditional.c");
    let obj = dir.0.join("conditional.o");
    fs::write(
        &src,
        r#"
        int printf(const char *, ...);
        long magnitude(long x) { return x < 0 ? -x : x; }
        unsigned smaller(unsigned x, unsigned y) { return x < y ? x : y; }
        long guarded(long x, volatile long *p) { return x ? *p : 0; }
        int count;
        int next(void) { return ++count; }
        int choose(int x) { return x ? next() : 7; }
        int divide(int x) { return x ? 24 / x : 1; }
        long lazy(long x, int ok) { return ok ? -x : 3; }
        int main(void) {
            unsigned seed = 193;
            long total = 0;
            volatile long value = 5;
            for (int i = 0; i != 32768; ++i) {
                seed = seed * 1664525u + 1013904223u;
                total += magnitude((int)seed) + smaller(seed, i);
                total += guarded(i & 1, (i & 1) ? &value : 0);
                total += choose(i & 1) + divide(i % 5);
            }
            printf("%ld %d %ld\n", total, count, lazy(-9223372036854775807L-1, 0));
        }
    "#,
    )
    .unwrap();
    compare(&src, "conditional-run", &[&[]]);
    for target in TARGETS {
        let out = Command::new(NATIVE)
            .args(["--target", target, "-O0", "--dump-ir", "-c"])
            .arg(&src)
            .arg("-o")
            .arg(&obj)
            .output()
            .unwrap();
        let ir = String::from_utf8(out.stderr).unwrap();
        assert!(out.status.success(), "{ir}");
        let body = |name: &str| {
            ir.split_once(&format!("func @{name}("))
                .unwrap()
                .1
                .split_once('}')
                .unwrap()
                .0
        };
        for name in ["magnitude", "smaller", "lazy"] {
            let code = body(name);
            assert!(
                code.contains("select ") && !code.contains("brif"),
                "{target} {name} {code}"
            );
        }
        for name in ["guarded", "choose", "divide"] {
            let code = body(name);
            assert!(code.contains("brif"), "{target} {name} {code}");
        }
    }
}

#[test]
fn rounding_builtins() {
    let src = source("rounding.c");
    compare(&src, "rounding", &[&[]]);
    let t = Temp::new("rounding-cross");
    for target in TARGETS {
        let out = Command::new(NATIVE)
            .args(["--target", target, "-O2", "-c"])
            .arg(&src)
            .arg("-o")
            .arg(t.0.join("round.o"))
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{target} {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn object_size_and_checked_memory() {
    compare_to(
        clang(),
        &source("object_size.c"),
        "object-size",
        &[&[], &["1"]],
    );
    let dir = Temp::new("object-size-mode");
    for mode in ["4", "-1", "n"] {
        let src = dir.0.join("mode.c");
        fs::write(
            &src,
            format!("long f(char *p, int n) {{ return __builtin_object_size(p, {mode}); }}"),
        )
        .unwrap();
        for cc in [CC, NATIVE] {
            let out = Command::new(cc)
                .arg("-c")
                .arg(&src)
                .arg("-o")
                .arg(dir.0.join("mode.o"))
                .output()
                .unwrap();
            assert!(
                !out.status.success(),
                "accepted invalid mode {mode} with {cc}"
            );
        }
    }
}

#[test]
fn arm_vector_registers_and_homogeneous_aggregates() {
    let dir = Temp::new("arm-vector-abi");
    let (a, b, exe) = (dir.0.join("a.o"), dir.0.join("b.o"), dir.0.join("test"));
    let callee = source("arm_vectors.c");
    let caller = source("arm_vector_user.c");
    for level in LEVELS {
        for target in ["aarch64-apple-darwin", "aarch64-unknown-linux-gnu"] {
            for path in [&callee, &caller] {
                let r = Command::new(NATIVE)
                    .args(["--target", target, level, "-c"])
                    .arg(path)
                    .arg("-o")
                    .arg(&a)
                    .env("FORGE_VERIFY_EACH_PASS", "1")
                    .output()
                    .unwrap();
                assert!(
                    r.status.success(),
                    "{target} {level} {path:?} {}",
                    String::from_utf8_lossy(&r.stderr)
                );
            }
        }
        if cfg!(target_arch = "aarch64") {
            for (one, two) in [(CC, NATIVE), (NATIVE, CC), (NATIVE, NATIVE)] {
                compile(one, level, &[&callee], &a);
                compile(two, level, &[&caller], &b);
                compile(CC, level, &[&a, &b], &exe);
                assert_eq!(execute(&exe, &[]), (0, vec![]), "{one} {two} {level}");
            }
        }
    }
}

#[test]
fn vector_builtin_permutations_and_conversions() {
    if cfg!(target_arch = "aarch64") {
        compare(&source("vector_builtins.c"), "vector-builtins", &[&[]]);
    }
    let dir = Temp::new("shuffle-targets");
    let code = r#"
typedef unsigned Q __attribute__((vector_size(16)));
typedef float F __attribute__((vector_size(16)));
F f(Q x, Q y) { return __builtin_convertvector(__builtin_shufflevector(x, y, 0, 7, 1, 6), F); }
"#;
    for target in [
        "aarch64-apple-darwin",
        "aarch64-unknown-linux-gnu",
        "x86_64-unknown-linux-gnu",
    ] {
        for level in LEVELS {
            cross_object(&dir, code, target, level);
        }
        for invalid in [
            code.replace("0, 7", "0, 8"),
            code.replace("0, 7", "0, -2"),
            code.replace("0, 7", "0, x[1]"),
            code.replace("0, 7, 1, 6", "0, 7, 1"),
            code.replace("x, y,", "x, (F)y,"),
            code.replace("float F", "double F"),
        ] {
            let (ok, why) = compile_for(&dir, target, &invalid);
            assert!(!ok && !why.contains("panicked"), "{invalid} {why}");
        }
    }
}

#[test]
fn arm_neon_integer_intrinsics() {
    if cfg!(target_arch = "aarch64") {
        compare(&source("neon.c"), "neon", &[&[]]);
    }
    let dir = Temp::new("neon-cross");
    for target in ["aarch64-apple-darwin", "aarch64-unknown-linux-gnu"] {
        for level in LEVELS {
            cross_object(&dir, include_str!("c/neon.c"), target, level);
        }
        for expr in [
            "vgetq_lane_u8(v, 16)",
            "vgetq_lane_u8(v, k)",
            "vgetq_lane_u8(v, -1)",
            "vshrn_n_u16(vreinterpretq_u16_u8(v), 9)",
            "vextq_u8(v,v,16)",
            "vsriq_n_u8(v,v,0)",
        ] {
            let code =
                format!("#include <arm_neon.h>\nvoid f(uint8x16_t v, int k) {{ (void)({expr}); }}");
            let (ok, why) = compile_for(&dir, target, &code);
            assert!(!ok && !why.contains("panicked"), "{expr} {why}");
        }
    }
}

#[test]
fn arm_broadcast_uses_one_register_duplication() {
    use object::{Object, ObjectSection};
    let dir = Temp::new("neon-broadcast");
    let code = r#"
        #include <arm_neon.h>
        uint8x16_t tags(uint8_t tag) { return vdupq_n_u8(tag); }
        int16x8_t bias(int16_t x) { return vdupq_n_s16(x); }
    "#;
    for target in ["aarch64-apple-darwin", "aarch64-unknown-linux-gnu"] {
        for level in ["-O2", "-O3"] {
            let bytes = cross_object(&dir, code, target, level);
            let file = object::File::parse(&*bytes).unwrap();
            let text = file.section_by_name(".text").unwrap().data().unwrap();
            for dup in [0x4e01_0c00, 0x4e02_0c00] {
                assert!(
                    text.as_chunks::<4>()
                        .0
                        .iter()
                        .any(|ins| u32::from_le_bytes(*ins) & !1023 == dup),
                    "{target} {level} missing dup {dup:08x}"
                );
            }
        }
    }
}

#[test]
fn nested_ranges_and_aggregate_initializers() {
    compare(&source("ranges.c"), "ranges", &[&[]]);
    let dir = Temp::new("ranges");
    let exe = dir.0.join("range-eval");
    for level in LEVELS {
        // Clang does not emit a variable range initializer with side effects.
        compile(NATIVE, level, &[&source("range_eval.c")], &exe);
        assert_eq!(execute(&exe, &[]).0, 0);
    }
    for target in [
        "aarch64-apple-darwin",
        "aarch64-unknown-linux-gnu",
        "x86_64-unknown-linux-gnu",
    ] {
        cross_object(&dir, include_str!("c/ranges.c"), target, "-O2");
        for bad in [
            "int a[3][3] = {[1 ... 2][1 ... 3] = 0};",
            "int a[9000][9000] = {[0 ... 8999][0 ... 8999] = 1};",
            "struct A { int n; } a[5]={[2 ... 1].n=42};",
            "struct A { int n; } a[5]={[0 ... 5].n=42};",
        ] {
            let (ok, why) = compile_for(&dir, target, bad);
            assert!(!ok && !why.contains("panicked"), "{bad} {why}");
        }
    }
}

fn dependency_fixture(tag: &str) -> Temp {
    let dir = Temp::new(tag);
    for dest in ["user", "sys", "src", "obj"] {
        fs::create_dir(dir.0.join(dest)).unwrap();
    }
    for (name, value) in [
        ("user/item #$.h", "#pragma once\n#define ITEM 11\n"),
        ("user/probe.h", "#define FOUND 1\n"),
        ("sys/outer.h", "#include \"inner.h\"\n"),
        ("sys/inner.h", "#define INNER 9\n"),
        ("force.h", "#define FORCED 22\n"),
        (
            "src/entry file.c",
            "#include <outer.h>\n#include \"item #$.h\"\n#include \"item #$.h\"\n#if __has_include(<probe.h>)\nint main(void){return ITEM+INNER+FORCED!=42;}\n#endif\n",
        ),
        (
            "common.rsp",
            "\u{feff}-Iuser -isystem sys\n-include 'force.h' -nostdinc \"src/entry file.c\"",
        ),
    ] {
        fs::write(dir.0.join(name), value).unwrap();
    }
    dir
}

#[test]
fn response_files_and_build_flags() {
    let dir = dependency_fixture("opts-args");
    let linker = if cfg!(target_os = "macos") {
        "-Wl,-dead_strip"
    } else {
        "-Wl,--gc-sections"
    };
    fs::write(dir.0.join("opts.rsp"),
       format!("@common.rsp -O2 -Wno-unused-variable -fno-strict-aliasing -pthread {linker} -o entry\\ file")).unwrap();
    for cc in [clang(), NATIVE] {
        let r = Command::new(cc)
            .current_dir(&dir.0)
            .arg("@opts.rsp")
            .output()
            .unwrap();
        assert!(
            r.status.success(),
            "{cc} {}",
            String::from_utf8_lossy(&r.stderr)
        );
        assert_eq!(execute(&dir.0.join("entry file"), &[]), (0, vec![]));
        fs::remove_file(dir.0.join("entry file")).unwrap();
    }
    fs::write(dir.0.join("cycle.rsp"), "@cycle.rsp").unwrap();
    let r = Command::new(NATIVE)
        .current_dir(&dir.0)
        .arg("@cycle.rsp")
        .output()
        .unwrap();
    assert!(!r.status.success() && String::from_utf8_lossy(&r.stderr).contains("response"));
    for target in [
        "aarch64-apple-darwin",
        "aarch64-unknown-linux-gnu",
        "x86_64-unknown-linux-gnu",
    ] {
        object_with(
            &dir,
            "#ifndef _REENTRANT\n#error missing thread mode\n#endif\nint x;",
            target,
            &["-pthread", "-fno-strict-aliasing", "-Wno-unused-parameter"],
        );
    }
}

#[test]
fn makefile_dependencies_from_the_native_preprocessor() {
    let dir = dependency_fixture("make-inputs");
    for (flags, dst) in [
        (&["-MM", "-MP", "-MF", "-"][..], "-"),
        (
            &[
                "-M",
                "-MP",
                "-MT",
                "literal txt",
                "-MQ",
                "special $ #.o",
                "-MTmore",
            ],
            "-",
        ),
        (&["-M", "-o", "obj/list.d", "-isysroot", "/"], "obj/list.d"),
        (&["-MMD", "-MP", "-c", "-o", "obj/out $#.o"], "obj/out $#.d"),
        (
            &[
                "-MD",
                "-MP",
                "-MFobj/sources.d",
                "-c",
                "-MQa b",
                "-o",
                "obj/only.o",
            ],
            "obj/sources.d",
        ),
    ] {
        let run = |cc| {
            let r = Command::new(cc)
                .current_dir(&dir.0)
                .args([
                    "-nostdinc",
                    "-Iuser",
                    "-isystem",
                    "sys",
                    "-include",
                    "force.h",
                    "src/entry file.c",
                ])
                .args(flags)
                .output()
                .unwrap();
            assert!(
                r.status.success(),
                "{cc} {flags:?} {}",
                String::from_utf8_lossy(&r.stderr)
            );
            if dst == "-" {
                String::from_utf8(r.stdout).unwrap()
            } else {
                let text = fs::read_to_string(dir.0.join(dst)).unwrap();
                fs::remove_file(dir.0.join(dst)).unwrap();
                text
            }
        };
        let expected = run(CC);
        let got = run(NATIVE);
        if cfg!(target_os = "macos") {
            assert_eq!(got, expected, "{flags:?}");
        }
        assert!(got.contains("user/probe.h"));
        assert_eq!(
            got.contains("sys/inner.h"),
            !flags.contains(&"-MMD") && !flags.contains(&"-MM")
        );
        assert!(got.contains("user/item\\ \\#$$.h"));
    }
}

#[test]
fn forwarding_macros_generated_headers_and_position_flags() {
    let dir = dependency_fixture("wp-files");
    let run = |cc, args: &[&str]| {
        let r = Command::new(cc)
            .current_dir(&dir.0)
            .args(args)
            .output()
            .unwrap();
        assert!(
            r.status.success(),
            "{cc} {args:?} {}",
            String::from_utf8_lossy(&r.stderr)
        );
        String::from_utf8(r.stdout).unwrap()
    };
    fs::write(dir.0.join("extra.c"), "#include \"not yet.h\"\n").unwrap();
    let missing = [
        "-MG",
        "-MM",
        "-MP",
        "-isysroot",
        "/",
        "-include",
        "extra force.h",
        "extra.c",
    ];
    assert_eq!(run(clang(), &missing), run(NATIVE, &missing));
    let args = [
        "@common.rsp",
        "-isysroot",
        "/",
        "-Wp,-MMD,wp.d",
        "-c",
        "-o",
        "wp.o",
    ];
    run(clang(), &args);
    let expected = fs::read(dir.0.join("wp.d")).unwrap();
    fs::remove_file(dir.0.join("wp.d")).unwrap();
    run(NATIVE, &args);
    if cfg!(target_os = "macos") {
        assert_eq!(fs::read(dir.0.join("wp.d")).unwrap(), expected);
    }
    for target in [
        "aarch64-apple-darwin",
        "aarch64-unknown-linux-gnu",
        "x86_64-unknown-linux-gnu",
    ] {
        for flag in ["-fpic", "-fPIC", "-fpie", "-fPIE"] {
            let apple = target.contains("apple");
            let pic = if apple || flag.contains('P') { 2 } else { 1 };
            let pie = if !apple && flag.eq_ignore_ascii_case("-fpie") {
                pic
            } else {
                0
            };
            let src = format!(
                "#if __PIC__!={pic} || __pic__!={pic} || __PIE__!={pie} || __pie__!={pie} || F!=8 || defined(G)\n#error option order\n#endif\nint x;"
            );
            object_with(&dir, &src, target, &["-DG=42", flag, "-Wp,-DF=8,-UG"]);
        }
    }
    let before = fs::read(dir.0.join("force.h")).unwrap();
    let r = Command::new(NATIVE)
        .current_dir(&dir.0)
        .args(["@common.rsp", "-M", "-MF", "force.h"])
        .output()
        .unwrap();
    assert!(!r.status.success());
    assert_eq!(fs::read(dir.0.join("force.h")).unwrap(), before);
}

#[test]
fn explicit_probabilities_are_hints_not_assumptions() {
    compare(&source("probability.c"), "probability", &[&[]]);
    let dir = Temp::new("probability-cross");
    for target in [
        "aarch64-apple-darwin",
        "aarch64-unknown-linux-gnu",
        "x86_64-unknown-linux-gnu",
    ] {
        cross_object(&dir, include_str!("c/probability.c"), target, "-O3");
        for prob in ["x", "-0.01", "1.01", "0.0/0.0"] {
            let code =
                format!("int f(int x){{return __builtin_expect_with_probability(x,0,{prob});}}");
            let (ok, why) = compile_for(&dir, target, &code);
            assert!(!ok && !why.contains("panicked"), "{code} {why}");
        }
    }
}

#[test]
fn atomic_compound_expressions_and_pointer_steps() {
    compare_to(
        clang(),
        &source("atomic_compound.c"),
        "atomic-compound",
        &[&[]],
    );
}

#[test]
fn dynamic_atomic_orders_and_weak_argument_are_evaluated_once() {
    compare(&source("atomic_order.c"), "atomic-order", &[&[]]);
}

#[test]
fn standard_atomic_types_flags_and_lock_free_queries() {
    compare(&source("atomic_header.c"), "atomic-header", &[&[]]);
}

#[test]
fn generic_atomic_accesses_preserve_object_representations() {
    compare(&source("atomic_generic.c"), "atomic-generic", &[&[]]);
}

#[test]
fn arm_unaligned_and_integer_features_follow_the_selected_target() {
    compare(&source("arm_unaligned.c"), "arm-unaligned", &[&[]]);
    let dir = Temp::new("arm-integer-features");
    // These additional predefines are part of Forge's ARM target, but
    // AArch64 GCC does not provide them for the runtime comparisons.
    let text = concat!(
        "#if defined(__aarch64__) && (__ARM_FEATURE_LDREX != 15 || !__ARM_NEON__)\n",
        "#error missing ARM target macros\n#endif\n",
        include_str!("c/arm_unaligned.c")
    );
    for target in [
        "aarch64-apple-darwin",
        "aarch64-unknown-linux-gnu",
        "x86_64-unknown-linux-gnu",
    ] {
        for level in LEVELS {
            let code = cross_object(&dir, text, target, level);
            assert!(!code.is_empty());
        }
    }
}
