//! What GNU C adds for x86-64: vectors, extensions of a function and the
//! intrinsics of <immintrin.h>, against GCC.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]
use std::{
    collections::BTreeMap,
    fmt::Write,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

#[allow(dead_code)]
#[path = "../src/x86/table.rs"]
mod table;
use table::Pointer;

const NATIVE: &str = env!("CARGO_BIN_EXE_forge-cc-native");

const PRELUDE: &str = r#"
#include <immintrin.h>
#include <stdio.h>
#include <string.h>
#define COPY(to, from, n) memcpy((to), (from), (n))
typedef unsigned char byte;
static unsigned long long state = 88172645463325252ull;
static unsigned long long next(void) {
    state ^= state << 13; state ^= state >> 7; state ^= state << 17;
    return state;
}
/* Lanes of one width, with the values where the operations change. */
static void fill(byte *p) {
    static const float floats[] = {0.0f, -0.0f, 0.5f, 1.5f, -2.5f, 1e10f, -3e9f, 1e-40f,
        __builtin_inff(), -__builtin_inff(), __builtin_nanf(""), 7.0f, 7.0f, 2147483648.0f};
    unsigned kind = next() % 8;
    for (int i = 0; i < 64; i += 8) {
        unsigned long long r = next(), s = next();
        float f[2]; double g; unsigned u[2]; unsigned short h[4];
        switch (kind) {
        case 0: r = s % 5 ? r : 0; break;
        case 1: f[0] = floats[r % 14]; f[1] = floats[s % 14]; COPY(&r, f, 8); break;
        case 2: g = floats[r % 14]; COPY(&r, &g, 8); break;
        case 3: f[0] = (float)(int)r / 256; f[1] = (float)(int)s / 65536; COPY(&r, f, 8); break;
        case 4: g = (double)(long long)r / (1ull << (s % 64)); COPY(&r, &g, 8); break;
        case 5: u[0] = r % 70; u[1] = s % 70; COPY(&r, u, 8); break;
        case 6: h[0] = r % 20; h[1] = 32760 + r / 32 % 16; h[2] = s % 3 - 1; h[3] = 65530 + s / 32 % 6;
                COPY(&r, h, 8); break;
        case 7: r = (r & 0x8080808080808080ull) | (s & 0x0101010101010101ull) * (r >> 60 ? 1 : 127); break;
        }
        COPY(p + i, &r, 8);
    }
}
/* Which NaN an operation gives depends on the order of its operands. */
static void numbers(byte *p, int n, int size) {
    for (int i = 0; i < n; i += size) {
        float f; double g;
        if (size == 4) { COPY(&f, p + i, 4); if (f != f) { f = 0; COPY(p + i, &f, 4); p[i] = 0x7f; } }
        else { COPY(&g, p + i, 8); if (g != g) { g = 0; COPY(p + i, &g, 8); p[i] = 0x7f; } }
    }
}
typedef void test(const byte *in, byte *out);
static void run(const char *name, test *f) {
    static _Alignas(64) byte in[512], out[256];
    unsigned long long hash = 14695981039346656037ull;
    for (int i = 0; i < 200; i++) {
        for (int j = 0; j < 512; j += 64) fill(in + j);
        memset(out, 0x5a, sizeof out);
        f(in, out);
        for (unsigned j = 0; j < sizeof out; j++) hash = (hash ^ out[j]) * 1099511628211ull;
    }
    printf("%s %016llx\n", name, hash);
}
"#;

fn c_type(c: char) -> (&'static str, usize) {
    match c {
        'x' => ("__m128i", 16),
        'y' => ("__m128", 16),
        'z' => ("__m128d", 16),
        'X' => ("__m256i", 32),
        'Y' => ("__m256", 32),
        'Z' => ("__m256d", 32),
        'b' => ("char", 1),
        'B' => ("unsigned char", 1),
        'h' => ("short", 2),
        'H' => ("unsigned short", 2),
        'i' => ("int", 4),
        'u' => ("unsigned", 4),
        'l' => ("long long", 8),
        'm' => ("unsigned long long", 8),
        'f' => ("float", 4),
        'g' => ("double", 8),
        _ => ("void", 0),
    }
}
/// The constants to try, among those that GCC accepts.
fn constants(name: &str) -> Vec<i64> {
    let wide = name.starts_with("_mm256_");
    let has = |s: &str| name.contains(s);
    let below = |n: i64| (0..n).collect();
    let lanes = |bytes: i64| below(if wide { 32 } else { 16 } / bytes);
    match name {
        _ if has("gather") => vec![1, 2, 4, 8],
        _ if has("extracti128") || has("extractf128") || has("inserti128") || has("insertf128") => {
            below(2)
        }
        _ if has("epi8") && (has("extract") || has("insert")) => lanes(1),
        _ if has("epi16") && (has("extract") || has("insert")) => lanes(2),
        _ if has("extract_epi32") || has("insert_epi32") || has("extract_ps") => lanes(4),
        _ if has("extract_epi64") || has("insert_epi64") => lanes(8),
        _ if has("_round_") => below(16),
        _ if has("_cmp_") => below(32),
        _ if has("cvtps_ph") || has("cvtss_sh") => below(8),
        _ if has("blend_ps") || has("blend_epi32") => vec![0, 1, 6, 9, 15],
        _ if has("blend_pd") || has("shuffle_pd") || has("permute_pd") => {
            below(if wide { 16 } else { 4 })
        }
        _ if has("sha1rnds4") => below(4),
        _ if has("alignr") || has("slli_si") || has("srli_si") || has("bslli") || has("bsrli") => {
            vec![0, 1, 4, 7, 8, 13, 15, 16, 17, 25, 31, 32, 255]
        }
        _ => vec![
            0, 1, 2, 3, 0x10, 0x1b, 0x31, 0x4e, 0x7f, 0x88, 0xa5, 0xd8, 0xff,
        ],
    }
}

/// The function and the call that try an intrinsic, unless the processor is
/// without it.
fn trial(row: &table::Row, name: &str, wide: bool, out: &mut String, calls: &mut String) {
    let needs = table::needs(row, wide);
    let here = match needs {
        "sse" | "sse2" => true,
        "sse3" => is_x86_feature_detected!("sse3"),
        "ssse3" => is_x86_feature_detected!("ssse3"),
        "sse4.1" => is_x86_feature_detected!("sse4.1"),
        "sse4.2" => is_x86_feature_detected!("sse4.2"),
        "popcnt" => is_x86_feature_detected!("popcnt"),
        "avx" => is_x86_feature_detected!("avx"),
        "avx2" => is_x86_feature_detected!("avx2"),
        "fma" => is_x86_feature_detected!("fma"),
        "f16c" => is_x86_feature_detected!("f16c"),
        "bmi" => is_x86_feature_detected!("bmi1"),
        "bmi2" => is_x86_feature_detected!("bmi2"),
        "lzcnt" => is_x86_feature_detected!("lzcnt"),
        "aes" => is_x86_feature_detected!("aes"),
        "pclmul" => is_x86_feature_detected!("pclmulqdq"),
        "vpclmulqdq" => is_x86_feature_detected!("vpclmulqdq"),
        "sha" => is_x86_feature_detected!("sha"),
        _ => panic!("{name}: unknown extension {needs}"),
    };
    let types = table::types(row, wide);
    // Shifts by a constant have code of their own.
    let shift = ["_slli_epi", "_srli_epi", "_srai_epi"]
        .iter()
        .any(|s| name.contains(s));
    let constant = types.iter().any(|t| t.0 == '#');
    let mut tries: Vec<_> = match constant {
        true => constants(name).into_iter().map(Some).collect(),
        false => vec![None],
    };
    if shift {
        tries.extend([0, 1, 7, 15, 16, 31, 32, 63, 64, 255, 256, -1].map(Some));
    }
    for imm in tries {
        let (mut body, mut args) = (String::new(), vec![]);
        let mut at = 0;
        for (i, &(c, pointer)) in types[1..].iter().enumerate() {
            let (ty, size) = c_type(c);
            let aligned = [
                "_load_", "_store_", "stream", "loadr", "storer", "store1", "_ps1", "_pd1",
            ];
            let off = usize::from(
                !aligned.iter().any(|s| name.contains(s))
                    && !name.contains("carry")
                    && !name.contains("borrow"),
            );
            match pointer {
                Pointer::Mutable => {
                    args.push(format!("({ty} *)(void *)(out + {})", 64 + 64 * i + off));
                    continue;
                }
                Pointer::Const => {
                    let ty = if name.contains("lddqu") || !ty.starts_with("__m") {
                        ty.to_owned()
                    } else {
                        format!("{ty}_u")
                    };
                    let off = if name.contains("load_") || off == 0 {
                        0
                    } else {
                        off
                    };
                    args.push(format!("(const {ty} *)(const void *)(in + 448 + {off})"));
                    continue;
                }
                Pointer::No if c == '#' || shift && i == 1 && imm.is_some() => {
                    args.push(imm.unwrap().to_string());
                    continue;
                }
                Pointer::No => {}
            }
            write!(body, " {ty} a{i}; COPY(&a{i}, in + {at}, {size});").unwrap();
            if name.contains("gather")
                && matches!(c, 'x' | 'X')
                && args
                    .last()
                    .is_some_and(|a: &String| a.starts_with("(const"))
            {
                // An index in the table.
                let lane = if name.contains("i64gather") {
                    "long long"
                } else {
                    "int"
                };
                write!(body, " {{ {lane} n[{size} / sizeof({lane})]; COPY(n, &a{i}, {size}); for (unsigned j = 0; j < {size} / sizeof({lane}); j++) n[j] = (n[j] & 7) - 2; COPY(&a{i}, n, {size}); }}").unwrap();
            }
            if name.contains("_bs") && !name.contains("bswap") || name.contains("bit_scan") {
                write!(body, " a{i} |= 1 << 30;").unwrap();
            }
            args.push(format!("a{i}"));
            at += size.max(4);
        }
        let call = format!("{name}({})", args.join(", "));
        let (ty, size) = c_type(types[0].0);
        if size == 0 {
            write!(body, " {call};").unwrap();
        } else {
            write!(body, " {ty} r = {call}; COPY(out, &r, {size});").unwrap();
        }
        match types[0].0 {
            'y' | 'Y' | 'f' => write!(body, " numbers(out, {size}, 4);").unwrap(),
            'z' | 'Z' | 'g' => write!(body, " numbers(out, {size}, 8);").unwrap(),
            _ => {}
        }
        let f = match imm {
            Some(imm) => format!("{name}__{}", imm.to_string().replace('-', "minus")),
            None => name.to_owned(),
        };
        writeln!(out, "__attribute__((noinline, target(\"{needs}\"))) static void test_{f}(const byte *in, byte *out) {{{body} }}").unwrap();
        if here {
            writeln!(calls, "    run(\"{f}\", test_{f});").unwrap();
        } else {
            writeln!(calls, "    (void)test_{f};").unwrap();
        }
    }
}

fn results(cc: &str, level: &str, file: &Path) -> Result<BTreeMap<String, String>, String> {
    let exe = file.with_extension(format!(
        "{}{level}",
        if cc == NATIVE { "native" } else { "gcc" }
    ));
    let result = Command::new(cc)
        .args(["-std=gnu11", level, "-o"])
        .args([&exe, file])
        .output()
        .unwrap();
    if !result.status.success() {
        return Err(format!(
            "{cc} {level}: {}",
            String::from_utf8_lossy(&result.stderr)
        ));
    }
    let result = Command::new(&exe).output().unwrap();
    if !result.status.success() {
        return Err(format!(
            "{cc} {level}: {:?} after {}",
            result.status,
            String::from_utf8_lossy(&result.stdout)
                .lines()
                .last()
                .unwrap_or("")
        ));
    }
    let text = String::from_utf8(result.stdout).unwrap();
    let pairs = text.lines().map(|line| line.split_once(' ').unwrap());
    Ok(pairs
        .map(|(name, hash)| (name.to_owned(), hash.to_owned()))
        .collect())
}

#[test]
fn intrinsics_give_the_bits_of_gcc() {
    let dir = Temp::new("intrinsics");
    let rows: Vec<_> = table::TABLES.iter().flat_map(|rows| rows.iter()).collect();
    let failures: Vec<String> = std::thread::scope(|scope| {
        let parts: Vec<_> = rows
            .chunks(rows.len().div_ceil(6))
            .enumerate()
            .map(|(i, rows)| {
                let file = dir.0.join(format!("part{i}.c"));
                scope.spawn(move || {
                    let (mut code, mut calls) = (PRELUDE.to_owned(), String::new());
                    for row in rows {
                        for (name, wide) in table::names(row) {
                            trial(row, &name, wide, &mut code, &mut calls);
                        }
                    }
                    write!(code, "int main(void) {{\n{calls}    return 0;\n}}\n").unwrap();
                    fs::write(&file, code).unwrap();
                    let expected = results("gcc", "-O1", &file).unwrap();
                    let mut failures = vec![];
                    for level in ["-O0", "-O1", "-O2", "-O3"] {
                        match results(NATIVE, level, &file) {
                            Err(text) => failures.push(text),
                            Ok(found) => {
                                assert_eq!(found.len(), expected.len());
                                let wrong = expected
                                    .iter()
                                    .filter(|(name, hash)| found.get(*name) != Some(hash));
                                failures.extend(wrong.map(|(name, _)| format!("{level} {name}")));
                            }
                        }
                    }
                    failures
                })
            })
            .collect();
        parts
            .into_iter()
            .flat_map(|part| part.join().unwrap())
            .collect()
    });
    assert!(
        failures.is_empty(),
        "{} are wrong:
{}",
        failures.len(),
        failures.join(
            "
"
        )
    );
}

/// Several of them at once, with memory that has no alignment.
const SEQUENCES: &str = r#"
__attribute__((noinline)) static void misaligned(const byte *in, byte *out) {
    const float *f = (const float *)(const void *)(in + 65);
    __m128i a = _mm_loadu_si128((const __m128i *)(const void *)in);
    a = _mm_xor_si128(a, _mm_loadu_si128((const __m128i_u *)(const void *)(in + 17)));
    a = _mm_add_epi32(a, *(const __m128i_u *)(const void *)(in + 35));
    __m128 b = _mm_and_ps(_mm_castsi128_ps(a), _mm_loadu_ps(f));
    _mm_storeu_si128((__m128i *)(void *)(out + 1), a);
    _mm_storeu_ps((float *)(void *)(out + 19), b);
}
__attribute__((noinline)) static void transposed(const byte *in, byte *out) {
    __m128 r[4]; COPY(r, in, 64);
    _MM_TRANSPOSE4_PS(r[0], r[1], r[2], r[3]);
    COPY(out, r, 64);
}
__attribute__((noinline)) static void sums(const byte *in, byte *out) {
    __m128i total = _mm_setzero_si128(), least = _mm_set1_epi8(-1);
    for (int i = 0; i < 512; i += 16) {
        __m128i v = _mm_load_si128((const __m128i *)(const void *)(in + i));
        total = _mm_add_epi64(total, _mm_sad_epu8(v, _mm_setzero_si128()));
        least = _mm_min_epu8(least, v);
        _mm_prefetch((const char *)in + i, _MM_HINT_T0);
    }
    _mm_store_si128((__m128i *)(void *)out, total);
    _mm_storel_epi64((__m128i *)(void *)(out + 16), least);
    *(int *)(void *)(out + 32) = _mm_movemask_epi8(_mm_cmpeq_epi8(least, total));
}
__attribute__((noinline, target("avx2,fma"))) static void wide(const byte *in, byte *out) {
    __m256 sum = _mm256_setzero_ps();
    __m256i index = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0), all = _mm256_setzero_si256();
    for (int i = 1; i < 400; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(in + i));
        all = _mm256_add_epi8(all, _mm256_permutevar8x32_epi32(v, index));
        sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(v), _mm256_set1_ps(0.5f), sum);
    }
    _mm256_storeu_si256((__m256i *)(void *)(out + 3), all);
    _mm256_storeu_ps((float *)(void *)(out + 64), sum);
    _mm256_zeroupper();
}
static inline __m128i twice(__m128i v) { return _mm_slli_epi16(_mm_add_epi16(v, v), 3); }
__attribute__((noinline)) static void constants(const byte *in, byte *out) {
    static const short table[8] = {1, -2, 3, -4, 5, -6, 7, -32768};
    __m128i v = twice(_mm_loadu_si128((const __m128i *)(const void *)table));
    v = _mm_packs_epi16(v, _mm_srai_epi16(v, 20));
    v = _mm_shuffle_epi32(_mm_unpacklo_epi8(v, _mm_set1_epi8(*in)), _MM_SHUFFLE(0, 1, 2, 3));
    COPY(out, &v, 16);
}
__attribute__((noinline)) static void allocated(const byte *in, byte *out) {
    byte *p = _mm_malloc(100, 64);
    out[0] = p && (unsigned long)p % 64 == 0;
    COPY(p, in, 64);
    _mm_stream_si128((__m128i *)(void *)(out + 16), _mm_load_si128((__m128i *)(void *)(p + 16)));
    _mm_sfence();
    _mm_free(p);
}
#include <cpuid.h>
static void processor(void) {
    unsigned a, b, c, d;
    printf("max %x", __get_cpuid_max(0, 0));
    if (__get_cpuid(1, &a, &b, &c, &d)) printf(" %x %x %x", a, c & ~bit_OSXSAVE, d);
    if (__get_cpuid_count(7, 0, &a, &b, &c, &d)) printf(" %x %d", b, !!(b & bit_AVX2));
    __cpuid(0x80000000, a, b, c, d);
    printf(" %x", a);
    __get_cpuid(1, &a, &b, &c, &d);
    if (c & bit_OSXSAVE) {
        __asm__ volatile("xgetbv" : "=a"(a), "=d"(d) : "c"(0));
        __asm__ volatile(".byte 0x0f, 0x01, 0xd0" : "=d"(c), "=a"(b) : "c"(0));
        printf(" %x %d %d", a, a == b, c == d);
    }
    __m128i v = _mm_set1_epi32(5), w = _mm_set1_epi32(6);
    __asm__("" : "+x"(v), "+x"(w));
    printf(" %d\n", _mm_cvtsi128_si32(_mm_sub_epi32(v, w)));
}
int main(void) {
    run("misaligned", misaligned);
    run("transposed", transposed);
    run("sums", sums);
    run("constants", constants);
    run("allocated", allocated);
    __asm__("" ::: "memory");
    processor();
    WIDE
    return 0;
}
"#;
#[test]
fn sequences_of_intrinsics() {
    let dir = Temp::new("sequences");
    let file = dir.0.join("x.c");
    let here = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    let wide = if here {
        "run(\"wide\", wide);"
    } else {
        "(void)wide;"
    };
    fs::write(
        &file,
        format!("{PRELUDE}{}", SEQUENCES.replace("WIDE", wide)),
    )
    .unwrap();
    let expected = results("gcc", "-O2", &file).unwrap();
    assert_eq!(expected.len(), 6 + usize::from(here));
    for level in ["-O0", "-O1", "-O2", "-O3"] {
        assert_eq!(results(NATIVE, level, &file).unwrap(), expected, "{level}");
    }
}

/// The instruction is there, once for each call, and the memory is read again
/// after it: the flag of a loop that waits is often an ordinary variable.
#[test]
fn pause_in_a_loop_that_waits() {
    use object::{Object, ObjectSection};
    let dir = Temp::new("pause");
    let (file, out) = (dir.0.join("x.c"), dir.0.join("x"));
    let code = r#"
#include <immintrin.h>
#include <pthread.h>
#include <unistd.h>
int started, ready;
static inline void relax(void) { _mm_pause(); }
__attribute__((noinline)) void wait_for(int *flag) { while (!*flag) relax(); }
__attribute__((noinline)) void three(void) { _mm_pause(); __pause(); __builtin_ia32_pause(); }
static void *waits(void *p) {
    __atomic_store_n(&started, 1, __ATOMIC_SEQ_CST);
    wait_for(&ready);
    return p;
}
int main(void) {
    pthread_t t;
    alarm(20);
    if (pthread_create(&t, 0, waits, &t)) return 1;
    while (!__atomic_load_n(&started, __ATOMIC_SEQ_CST)) three();
    usleep(20000);
    __atomic_store_n(&ready, 1, __ATOMIC_SEQ_CST);
    return pthread_join(t, 0);
}
"#;
    fs::write(&file, code).unwrap();
    for level in ["-O0", "-O1", "-O2", "-O3"] {
        for cc in ["gcc", NATIVE] {
            let args = ["-fsystem-headers", level];
            let args = &args[usize::from(cc != NATIVE)..];
            build(cc, &[args, &["-c"]].concat(), &[&file], &out).unwrap();
            let bytes = fs::read(&out).unwrap();
            let object = object::File::parse(&*bytes).unwrap();
            let text = object.sections().map(|s| match s.kind() {
                object::SectionKind::Text => s.data().unwrap(),
                _ => &[],
            });
            let found: usize = text
                .map(|t| t.windows(2).filter(|w| *w == [0xf3, 0x90]).count())
                .sum();
            assert!(found >= 4, "{cc} {level}: {found}");
            build(cc, args, &[&file], &out).unwrap();
            let status = Command::new(&out).status().unwrap();
            assert!(status.success(), "{cc} {level}: {status}");
        }
    }
}

/// The attributes of a function belong to its name in C, as in <error.h>, and
/// not to the symbol that two of them can share.
#[test]
fn two_names_of_one_symbol() {
    let dir = Temp::new("names");
    let (file, exe) = (dir.0.join("x.c"), dir.0.join("x"));
    let code = r#"
#include <stdio.h>
#include <stdlib.h>
#define NOINLINE __attribute__((noinline))
void stop(int); int stopped;
extern void stop_now(int) __asm__("stop") __attribute__((noreturn));
extern void end(int) __attribute__((noreturn));
extern void maybe_end(int) __asm__("end");
#if ORDER
NOINLINE void stop(int n) { stopped++; if (n) exit(n - 7); }
void end(int n) { stopped += 10; exit(n - 7); }
#endif
NOINLINE int one(int n) { if (n) stop(0); else stop_now(9); return n + stopped; }
NOINLINE int two(int n) { if (n > 5) maybe_end(7); return n; }
int main(int argc, char **argv) {
    int n = one(argc);
    printf("%d %d\n", n, stopped);
    printf("%d\n", two(argc));
    fflush(stdout);
    if (argc) stop_now(7);
    puts("no");
    return 1;
}
#if !ORDER
NOINLINE void stop(int n) { stopped++; if (n) exit(n - 7); }
void end(int n) { stopped += 10; exit(n - 7); }
#endif
"#;
    fs::write(&file, code).unwrap();
    for order in ["-DORDER=0", "-DORDER=1"] {
        build("gcc", &["-O2", order], &[&file], &exe).unwrap();
        let expected = output(&exe);
        for level in ["-O0", "-O1", "-O2", "-O3"] {
            build(NATIVE, &["-fsystem-headers", level, order], &[&file], &exe).unwrap();
            assert_eq!(output(&exe), expected, "{level} {order}");
        }
    }
}

/// Not only for x86-64, but the version of GCC is.
#[test]
fn arguments_that_a_function_forwards() {
    let dir = Temp::new("forward");
    let input = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/c/forward.c");
    let run = |cc: &str, level: &str| {
        let exe = dir.0.join("exe");
        let hosted = ["-fsystem-headers", "-std=gnu11", level];
        build(cc, &hosted[usize::from(cc != NATIVE)..], &[&input], &exe).unwrap();
        let out = Command::new(exe).output().unwrap();
        assert_eq!(out.status.code(), Some(7), "{cc} {level}");
        String::from_utf8(out.stdout).unwrap()
    };
    // Without optimization GCC keeps the call that has the attribute `error`.
    let expected = run("gcc", "-O2");
    for level in ["-O0", "-O1", "-O2", "-O3"] {
        assert_eq!(run(NATIVE, level), expected, "{level}");
    }
}

#[test]
fn a_function_has_to_have_the_extension() {
    let dir = Temp::new("extension");
    let file = dir.0.join("x.c");
    let compile = |cc: &str, code: &str| {
        fs::write(&file, code).unwrap();
        let mut cmd = Command::new(cc);
        if cc == "gcc" {
            cmd.arg("-march=x86-64");
        }
        cmd.args(["-c", "-O2", "-o"])
            .args([&dir.0.join("x.o"), &file]);
        cmd.output().unwrap()
    };
    // No declaration, extension, constant or argument.
    for code in [
        "int f(int a) { return _rotl(a, 3); }",
        "#include <immintrin.h>\nint f(__m128i a) { return _mm_extract_epi32(a, 1); }",
        "#include <immintrin.h>\n__attribute__((target(\"avx\"))) __m256i f(__m256i a) { return _mm256_add_epi32(a, a); }",
        "#include <immintrin.h>\n__m128i f(__m128i a, int n) { return _mm_shuffle_epi32(a, n); }",
        "#include <immintrin.h>\n__attribute__((target(\"avx\"))) __m256i f(__m256i a) { return _mm256_extractf128_si256(a, 2); }",
        "#include <immintrin.h>\n__m128i f(__m128i a) { return _mm_add_epi32(a); }",
        "#include <immintrin.h>\n__m128i f(__m128 a) { return _mm_add_epi32(a, a); }",
    ] {
        for cc in [NATIVE, "gcc"] {
            assert!(
                !compile(cc, &format!("{code}\n")).status.success(),
                "{cc}: {code}"
            );
        }
    }
    // The program's own function has precedence.
    let code = "#include <immintrin.h>\nstatic int _rotl(int a, int n) { return a - n; }\nint f(int a) { return _rotl(a, a); }\nstatic __m128i _mm_abs_epi8(__m128i a) { return a; }\n__m128i g(__m128i a) { return _mm_abs_epi8(a); }\n";
    let result = compile(NATIVE, code);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
}

struct Temp(PathBuf);
impl Temp {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("native-x86-{tag}-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}
fn build(cc: &str, args: &[&str], files: &[&Path], out: &Path) -> Result<(), String> {
    let mut cmd = Command::new(cc);
    if cc != NATIVE {
        cmd.arg("-w");
    }
    cmd.args(args).args(files).arg("-o").arg(out);
    let result = cmd.output().unwrap();
    match result.status.success() {
        true => Ok(()),
        false => Err(format!(
            "{cmd:?}\n{}",
            String::from_utf8_lossy(&result.stderr)
        )),
    }
}
fn output(exe: &Path) -> String {
    let mut cmd = Command::new(exe);
    if is_x86_feature_detected!("avx2") {
        cmd.arg("wide");
    }
    let result = cmd.output().unwrap();
    assert!(result.status.success(), "{exe:?}: {:?}", result.status);
    String::from_utf8(result.stdout).unwrap()
}

#[test]
fn vectors_between_compilers() {
    let dir = Temp::new("vectors");
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/c/vectors.c");
    let (exe, functions, caller) = (dir.0.join("x"), dir.0.join("f.o"), dir.0.join("m.o"));
    build("gcc", &["-O1"], &[&source], &exe).unwrap();
    let expected = output(&exe);
    for level in ["-O0", "-O1", "-O2", "-O3"] {
        build(NATIVE, &[level], &[&source], &exe).unwrap();
        assert_eq!(output(&exe), expected, "{level}");
        for (one, other) in [(NATIVE, "gcc"), ("gcc", NATIVE)] {
            build(one, &[level, "-c", "-DPART=1"], &[&source], &functions).unwrap();
            build(other, &[level, "-c", "-DPART=2"], &[&source], &caller).unwrap();
            build("gcc", &[], &[&functions, &caller], &exe).unwrap();
            assert_eq!(output(&exe), expected, "{one} {level}");
        }
    }
}

/// A union of a vector and of a floating value over its first half is in one
/// register, unlike one that has something else in the second half.
#[test]
fn unions_of_a_vector_between_compilers() {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/c/vector-unions.c");
    let clang = |cc: &&str| Command::new(cc).arg("--version").output().is_ok();
    let clang = ["clang", "clang-19", "clang-18"].into_iter().find(clang);
    for other in ["gcc"].into_iter().chain(clang) {
        let dir = Temp::new(&format!("unions-{other}"));
        let (exe, functions, caller) = (dir.0.join("x"), dir.0.join("f.o"), dir.0.join("m.o"));
        build(other, &["-O1"], &[&source], &exe).unwrap();
        let expected = output(&exe);
        for level in ["-O0", "-O1", "-O2", "-O3"] {
            build(NATIVE, &[level], &[&source], &exe).unwrap();
            assert_eq!(output(&exe), expected, "{level}");
            for (one, two) in [(NATIVE, other), (other, NATIVE)] {
                build(one, &[level, "-c", "-DPART=1"], &[&source], &functions).unwrap();
                build(two, &[level, "-c", "-DPART=2"], &[&source], &caller).unwrap();
                build(other, &[], &[&functions, &caller], &exe).unwrap();
                assert_eq!(output(&exe), expected, "{one} {two} {level}");
            }
        }
    }
}

/// An array in a packed record says where its elements are, whatever the
/// expression that gets there. GCC takes some of these for aligned ones.
#[test]
fn elements_of_a_packed_array() {
    let dir = Temp::new("packed");
    let (file, exe) = (dir.0.join("x.c"), dir.0.join("x"));
    let forms = [
        "p->v[1]",
        "p->v[i]",
        "1[p->v]",
        "*p->v",
        "*(p->v + i)",
        "*(i + p->v)",
        "*&p->v[i]",
        "p->m[1][i]",
        "**p->m",
        "*(*(p->m + i) + 1)",
        "*p->m[i]",
        "p->one[i].v",
        "p->one->v",
        "(&p->one[i])->v",
        "(p->one + 1)->v",
        "*(p->v + 2 - i)",
        "p->in.v[i]",
        "p->in.one[1].v",
        "p->u.v[i]",
        "((const v4si *)p->v)[1]",
    ];
    let mut code = String::from(
        r#"
typedef int v4si __attribute__((vector_size(16)));
struct One { v4si v; };
struct Inner { int n; v4si v[2]; struct One one[2]; };
struct __attribute__((packed)) P {
    char c; v4si v[2], m[2][2]; struct One one[2]; struct Inner in; union { v4si v[2]; long l; } u;
};
static _Alignas(16) char bytes[sizeof(struct P) + 16];
static int same(v4si a, const void *b) { return !__builtin_memcmp(&a, b, 16); }
"#,
    );
    let mut calls = String::new();
    for (n, form) in forms.iter().enumerate() {
        let plain = form.replace("(const v4si *)", "");
        write!(
            code,
            "__attribute__((noinline)) v4si add{n}(struct P *p, v4si a, int i) {{ return a + {form}; }}
__attribute__((noinline)) void set{n}(struct P *p, v4si a, int i) {{ {plain} = a; }}
__attribute__((noinline)) const void *at{n}(struct P *p, int i) {{ return &{form}; }}\n"
        )
        .unwrap();
        writeln!(
            calls,
            "    if (!same(add{n}(p, zero, i), at{n}(p, i))) return {n} + 1;
    set{n}(p, a, i); if (!same(a, at{n}(p, i))) return {n} + 101; a += 7;"
        )
        .unwrap();
    }
    write!(
        code,
        "int main(int argc, char **argv) {{
    v4si zero = {{0}}, a = {{1, 2, 3, 4}}; int i = argc;
    struct P *p = (struct P *)(bytes + (argc & 1) * 2);
    for (unsigned j = 0; j < sizeof *p; j++) ((char *)p)[j] = j * 3;
{calls}    return 0;
}}\n"
    )
    .unwrap();
    fs::write(&file, code).unwrap();
    for level in ["-O0", "-O1", "-O2", "-O3"] {
        build(NATIVE, &[level], &[&file], &exe).unwrap();
        let status = Command::new(&exe).status().unwrap();
        assert!(status.success(), "{level}: {status}");
    }
}

#[test]
fn extensions_are_known_where_they_hold() {
    let dir = Temp::new("macros");
    let (file, out) = (dir.0.join("x.c"), dir.0.join("x.o"));
    let code = r#"
#if !defined __SSE2__ || defined __AVX__ || defined __BMI2__ || defined __AVX2__ || defined __AVX512F__
#error the base architecture
#endif
#pragma GCC push_options
#pragma GCC target("avx2,bmi2")
#if !defined __AVX2__ || !defined __AVX__ || !defined __SSE4_2__ || !defined __BMI2__ || defined __FMA__
#error the pragma
#endif
#pragma GCC target("fma")
#ifndef __FMA__
#error two pragmas
#endif
int f(__attribute__((vector_size(32))) int *p) { return (*p + *p)[1]; }
#pragma GCC pop_options
#if defined __AVX__ || defined __BMI2__ || defined __FMA__
#error pop_options
#endif
__attribute__((target("avx", "bmi"))) int g(__attribute__((vector_size(32))) int *p) { return (*p + *p)[1]; }
_Pragma("GCC target(\"sse4.1\")")
#ifndef __SSE4_1__
#error the operator
#endif
#pragma GCC reset_options
#ifdef __SSE3__
#error reset_options
#endif
"#;
    let options = r#"
#if !defined __AVX2__ || !defined __BMI2__ || !defined __SSE4_2__ || !defined __POPCNT__ || defined __BMI__
#error the options
#endif
int f(__attribute__((vector_size(32))) int *p) { return (*p + *p)[1]; }
"#;
    for cc in [NATIVE, "gcc"] {
        let base: &[&str] = if cc == "gcc" {
            &["-march=x86-64", "-c", "-O2"]
        } else {
            &["-c", "-O2"]
        };
        let with_ext: &[&str] = if cc == "gcc" {
            &["-march=x86-64", "-c", "-O2", "-mavx2", "-mbmi2"]
        } else {
            &["-c", "-O2", "-mavx2", "-mbmi2"]
        };
        fs::write(&file, code).unwrap();
        build(cc, base, &[&file], &out).unwrap();
        fs::write(&file, options).unwrap();
        build(cc, with_ext, &[&file], &out).unwrap();
    }
}

#[test]
fn wrong_vectors_and_targets() {
    let dir = Temp::new("refused");
    let (file, out) = (dir.0.join("x.c"), dir.0.join("x.o"));
    let vector = |n: u32| format!("typedef int v __attribute__((vector_size({n})));\n");
    let both = [
        "v f(v a, double x) { return a + x; }",
        "typedef float w __attribute__((vector_size(16))); v f(w a) { return a; }",
        "typedef short w __attribute__((vector_size(16))); v f(v a, w b) { return a + b; }",
        "v f(v a) { return a << 1.5f; }",
        "int f(v a) { return a ? 1 : 2; }",
        "int f(v a) { return (int)a; }",
        "v a = {1, 2, 3, 4, 5}; int b[a[0]];",
        "__attribute__((target(\"no-such-extension\"))) void f(void) {}",
    ];
    for code in both {
        fs::write(&file, vector(16) + code + "\n").unwrap();
        for cc in ["gcc", NATIVE] {
            assert!(
                build(cc, &["-c", "-O1"], &[&file], &out).is_err(),
                "{cc}: {code}"
            );
        }
    }
    // What GCC has and this compiler has not: it says so.
    let own = [
        (
            16,
            "__attribute__((target(\"avx512f\"))) void f(void) {}",
            "avx512f",
        ),
        (16, "#pragma GCC target(\"avx512f\")", "avx512f"),
        (64, "v f(v a) { return a; }", "vector_size"),
        (8, "v f(v a) { return a; }", "vector_size"),
        (32, "v f(v a) { return a; }", "avx"),
        (16, "void g(int, ...); void f(v a) { g(1, a); }", "variadic"),
        (
            16,
            "#include <stdarg.h>\nv f(int n, ...) { va_list ap; va_start(ap, n); return va_arg(ap, v); }",
            "variadic",
        ),
        (
            32,
            "struct S { v a; }; __attribute__((target(\"avx\"))) struct S f(struct S a) { return a; }",
            "vector",
        ),
        (
            16,
            "int other(int) __asm__(\"labs\"); extern inline __attribute__((gnu_inline)) int labs(int x) { return other(x); } int f(int x) { return labs(x); }",
            "second name",
        ),
        (
            16,
            "int g(int, ...); static inline __attribute__((always_inline)) int f(int n, ...) { return g(n, __builtin_va_arg_pack()); } int h(void) { return f(1, 2); }",
            "__builtin_va_arg_pack",
        ),
        (
            16,
            "int g(int, ...); extern inline __attribute__((always_inline, gnu_inline)) int f(int n, ...) { static int calls; return g(calls++, __builtin_va_arg_pack()); } int h(void) { return f(1, 2); }",
            "static object",
        ),
    ];
    for (size, code, message) in own {
        fs::write(&file, vector(size) + code + "\n").unwrap();
        build("gcc", &["-c", "-O1"], &[&file], &out).unwrap();
        let error = build(NATIVE, &["-c", "-O1"], &[&file], &out).expect_err(code);
        let error = error.lines().last().unwrap();
        assert!(error.contains(message), "{code}: {error}");
    }
}
