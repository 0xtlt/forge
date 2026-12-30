//! Real Clang integration tests: compile a rich C fixture via local `clang`
//! and verify zero parse errors plus exact struct layout agreement with Clang.

use std::process::Command;

use forge_llvm_ir::ast::Type;
use forge_llvm_ir::{Census, DataLayout, parse};

const RICH_C_FIXTURE: &str = r#"
#include <stdarg.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__x86_64__)
#include <emmintrin.h>
#endif

struct Bitfields {
    unsigned a : 3;
    unsigned b : 13;
    unsigned c : 20;
    int d : 5;
};

struct __attribute__((packed)) PackedRec {
    uint8_t tag;
    uint32_t value;
    uint16_t flags;
    void *ptr;
};

struct AlignRec {
    uint8_t tag;
    uint32_t value;
    uint8_t pad_byte;
    double score;
    struct PackedRec nested;
};

union TaggedUnion {
    int64_t i;
    double f;
    uint8_t bytes[8];
};

static _Thread_local uint64_t tls_counter = 7;
static _Atomic uint32_t global_atomic = 0;
static volatile uint32_t mmio_reg = 0;

__attribute__((constructor))
static void init_hook(void) {
    tls_counter += 1;
}

typedef int (*binop_fn)(int, int);

static int op_add(int x, int y) { return x + y; }
static int op_sub(int x, int y) { return x - y; }

static binop_fn ops_table[2] = { op_add, op_sub };

int sum_varargs(int count, ...) {
    va_list ap;
    va_start(ap, count);
    int total = 0;
    for (int i = 0; i < count; i++) {
        total += va_arg(ap, int);
    }
    va_end(ap);
    return total;
}

int switch_and_bitfields(struct Bitfields *bf, int sel) {
    int acc = (int)bf->a + (int)bf->b + (int)bf->c + bf->d;
    switch (sel) {
        case 0: acc += ops_table[0](sel, 10); break;
        case 1: acc += ops_table[1](sel, 20); break;
        case 2: acc ^= 0x55; break;
        default: acc -= 3; break;
    }
    return acc;
}

uint32_t atomics_and_volatile(uint32_t x) {
    mmio_reg = x;
    uint32_t old = atomic_fetch_add_explicit(&global_atomic, x, memory_order_acq_rel);
    uint32_t expected = old;
    atomic_compare_exchange_weak_explicit(
        &global_atomic, &expected, old + 1, memory_order_seq_cst, memory_order_acquire
    );
    atomic_thread_fence(memory_order_seq_cst);
    __asm__ __volatile__("" ::: "memory");
    return old + mmio_reg + (uint32_t)tls_counter;
}

size_t fortify_and_union(char *dst, size_t n, union TaggedUnion u, struct AlignRec *rec) {
    char local[32];
    memcpy(local, u.bytes, 8);
    int written = snprintf(local + 8, sizeof(local) - 8, "%lld", (long long)u.i);
    if (written > 0 && n >= 16) {
        memcpy(dst, local, 16);
    }
    double s = rec ? rec->score : 0.0;
    uint32_t v = rec ? rec->nested.value : 0;
    return sizeof(struct AlignRec) + offsetof(struct AlignRec, score) + sizeof(struct PackedRec) + (size_t)s + v;
}

#if defined(__aarch64__)
uint32_t simd_dot(const uint32_t *a, const uint32_t *b) {
    uint32x4_t va = vld1q_u32(a);
    uint32x4_t vb = vld1q_u32(b);
    uint32x4_t prod = vmulq_u32(va, vb);
    return vgetq_lane_u32(prod, 0) + vgetq_lane_u32(prod, 1)
         + vgetq_lane_u32(prod, 2) + vgetq_lane_u32(prod, 3);
}
#elif defined(__x86_64__)
int simd_dot(const int *a, const int *b) {
    __m128i va = _mm_loadu_si128((const __m128i *)a);
    __m128i vb = _mm_loadu_si128((const __m128i *)b);
    __m128i sum = _mm_add_epi32(va, vb);
    return _mm_cvtsi128_si32(sum);
}
#endif
"#;

fn unique_temp_dir(tag: &str) -> std::path::PathBuf {
    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("forge-llvm-ir-{tag}-{pid}-{nanos}"));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn parses_real_clang_unoptimized_optimized_and_debug_ir() {
    let clang_ok = Command::new("clang")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success());
    if !clang_ok {
        eprintln!("skipping clang integration test: `clang` not found in PATH");
        return;
    }

    let dir = unique_temp_dir("clang-fixture");
    let c_path = dir.join("fixture.c");
    std::fs::write(&c_path, RICH_C_FIXTURE).unwrap();

    // 1. Pre-pass IR (-O2 -Xclang -disable-llvm-passes) - Forge's primary ingestion mode.
    // 2. Same with -g (exercises #dbg_declare/#dbg_value records and !DI* line-table metadata).
    // 3. Optimized IR (-O2 -S -emit-llvm) - exercises more flags, phis, vector ops, and attrs.
    let modes: &[(&str, &[&str])] = &[
        (
            "nopass.ll",
            &["-O2", "-Xclang", "-disable-llvm-passes", "-S", "-emit-llvm"],
        ),
        (
            "nopass_dbg.ll",
            &[
                "-O2",
                "-g",
                "-Xclang",
                "-disable-llvm-passes",
                "-S",
                "-emit-llvm",
            ],
        ),
        ("opt.ll", &["-O2", "-S", "-emit-llvm"]),
    ];

    for (name, flags) in modes {
        let ll_path = dir.join(name);
        let out = Command::new("clang")
            .args(*flags)
            .arg(&c_path)
            .arg("-o")
            .arg(&ll_path)
            .output()
            .expect("spawn clang");
        assert!(
            out.status.success(),
            "clang failed for {name}: {}",
            String::from_utf8_lossy(&out.stderr)
        );

        let ir = std::fs::read_to_string(&ll_path).unwrap();
        let module = parse(&ir).unwrap_or_else(|e| {
            panic!("failed to parse Clang {name}: {e}");
        });
        let census = Census::analyze(&module);
        assert!(census.functions_defined >= 5, "{name}: too few defined functions");
        assert!(census.instructions > 50, "{name}: too few instructions");

        if *name == "nopass.ll" {
            // Verify DataLayout agrees with Clang on struct.AlignRec and struct.PackedRec.
            let dl_str = module
                .target_datalayout
                .expect("Clang IR must include target datalayout");
            let dl = DataLayout::parse(dl_str).expect("parse Clang datalayout");
            let packed_ty = Type::NamedStruct("struct.PackedRec");
            // uint8(1) + uint32(4) + uint16(2) + ptr(8) = 15 bytes, align 1
            assert_eq!(dl.size_of(&packed_ty, &module.named_types).unwrap(), 15);
            assert_eq!(dl.abi_align_of(&packed_ty, &module.named_types).unwrap(), 1);

            let align_ty = Type::NamedStruct("struct.AlignRec");
            // tag(0..1), value(4..8), pad_byte(8..9), score(16..24), nested(24..39) -> align 8 -> 40 bytes
            assert_eq!(dl.abi_align_of(&align_ty, &module.named_types).unwrap(), 8);
            assert_eq!(dl.size_of(&align_ty, &module.named_types).unwrap(), 40);
            // GEP offset to `score` (field 3) must be 16.
            assert_eq!(
                dl.gep_const_offset(&align_ty, &[0, 3], &module.named_types)
                    .unwrap(),
                16
            );
        }

        if *name == "nopass_dbg.ll" {
            assert!(
                !module.debug.locations.is_empty(),
                "expected !DILocation entries in -g IR"
            );
            assert!(
                !module.debug.subprograms.is_empty(),
                "expected !DISubprogram entries in -g IR"
            );
            assert!(
                !module.debug.files.is_empty(),
                "expected !DIFile entries in -g IR"
            );
        }
    }

    std::fs::remove_dir_all(&dir).unwrap();
}
