//! Deterministic mutation/truncation fuzz tests (must never panic) and
//! multi-MB synthetic stress/performance test.

use std::fmt::Write as _;
use std::time::Instant;

use forge_llvm_ir::parse;

const SEED_CORPUS: &[&str] = &[
    r#"
source_filename = "seed1.c"
target datalayout = "e-m:o-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-n32:64-S128-Fn32"
target triple = "arm64-apple-macosx15.0.0"

%struct.Node = type { i32, ptr, <{ i8, i16 }> }

@g = private unnamed_addr constant [4 x i8] c"abc\00", align 1

define i32 @f(ptr noundef %p, i32 %n) #0 !dbg !5 {
entry:
  #dbg_value(i32 %n, !6, !DIExpression(), !7)
  %gep = getelementptr inbounds nusw %struct.Node, ptr %p, i64 0, i32 0
  %v = load i32, ptr %gep, align 4, !tbaa !8
  %c = icmp samesign ult i32 %v, %n
  br i1 %c, label %then, label %else
then:
  %a = add nsw i32 %v, 1
  br label %exit
else:
  %b = sub i32 %v, 1
  br label %exit
exit:
  %r = phi i32 [ %a, %then ], [ %b, %else ]
  ret i32 %r
}

attributes #0 = { nounwind memory(readwrite) "target-cpu"="apple-m1" }
!5 = distinct !DISubprogram(name: "f", file: !1, line: 1, scopeLine: 1, unit: !0)
!7 = !DILocation(line: 3, column: 2, scope: !5)
!8 = !{!9, !9, i64 0}
"#,
    r#"
define void @atomics(ptr %p) {
  %c = cmpxchg weak ptr %p, i64 0, i64 1 acq_rel acquire, align 8
  %r = atomicrmw add ptr %p, i64 2 seq_cst, align 8
  fence seq_cst
  call void asm sideeffect "nop", "~{memory}"()
  ret void
}
"#,
    r#"
@tbl = global [2 x ptr] [ptr getelementptr inbounds (i8, ptr @tbl, i64 8), ptr null]
define i32 @sw(i32 %x) {
  switch i32 %x, label %def [ i32 0, label %b0 i32 1, label %b1 ]
b0:
  ret i32 10
b1:
  ret i32 20
def:
  ret i32 -1
}
"#,
];

struct XorShift64(u64);

impl XorShift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

#[test]
fn fuzz_truncations_and_mutations_never_panic() {
    let mut tested = 0usize;

    // 1. Every UTF-8 char boundary prefix truncation of every seed file.
    for seed in SEED_CORPUS {
        let mut step = 1usize;
        let mut i = 0usize;
        while i < seed.len() {
            if seed.is_char_boundary(i) {
                let _ = parse(&seed[..i]);
                tested += 1;
            }
            i += step;
            if i > 200 {
                step = 7;
            }
        }
    }

    // 2. 600 deterministic random mutations (flips, deletions, insertions, slices).
    let mut rng = XorShift64(0x9E37_79B9_7F4A_7C15);
    let alphabet = b" \n\t;\"'%@!#$()*[]{},:=<>0123456789abcdefiptrx_-\\";
    for iter in 0..600 {
        let seed = SEED_CORPUS[iter % SEED_CORPUS.len()];
        let mut buf = seed.as_bytes().to_vec();
        let edits = (rng.next() % 8) as usize + 1;
        for _ in 0..edits {
            if buf.is_empty() {
                break;
            }
            let pos = (rng.next() as usize) % buf.len();
            match rng.next() % 4 {
                0 => {
                    // Replace byte with IR syntax byte.
                    buf[pos] = alphabet[(rng.next() as usize) % alphabet.len()];
                }
                1 => {
                    // Delete a small span.
                    let span = ((rng.next() % 16) as usize).min(buf.len() - pos);
                    buf.drain(pos..pos + span);
                }
                2 => {
                    // Insert a small burst of syntax characters.
                    let ch = alphabet[(rng.next() as usize) % alphabet.len()];
                    buf.insert(pos, ch);
                }
                _ => {
                    // Truncate at random point.
                    buf.truncate(pos);
                }
            }
        }
        let s = String::from_utf8_lossy(&buf);
        let _ = parse(&s);
        tested += 1;
    }

    // 3. Pathological deeply nested types, constants, and metadata must hit NestingLimit, never stack overflow.
    let deep_arrays = format!(
        "@g = global {}i8{} zeroinitializer",
        "[1 x ".repeat(300),
        "]".repeat(300)
    );
    assert!(parse(&deep_arrays).is_err());
    tested += 1;

    let deep_bitcast = format!(
        "@g = global ptr {}null{}",
        "bitcast (ptr ".repeat(300),
        " to ptr)".repeat(300)
    );
    assert!(parse(&deep_bitcast).is_err());
    tested += 1;

    let deep_meta = format!("!0 = !{}{}", "{!{".repeat(300), "}}".repeat(300));
    assert!(parse(&deep_meta).is_err());
    tested += 1;

    assert!(tested >= 700, "expected >= 700 fuzz inputs, ran {tested}");
}

#[test]
fn stress_parses_multi_megabyte_module() {
    let mut ir = String::with_capacity(5 * 1024 * 1024);
    ir.push_str("source_filename = \"stress.c\"\n");
    ir.push_str("target datalayout = \"e-m:o-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-n32:64-S128-Fn32\"\n");
    ir.push_str("target triple = \"arm64-apple-macosx15.0.0\"\n");
    ir.push_str("%struct.Rec = type { i32, i32, i64, ptr }\n");
    ir.push_str("@g_data = internal global [64 x i64] zeroinitializer, align 8\n");

    let num_fns = 4000usize;
    for f in 0..num_fns {
        let _ = writeln!(
            ir,
            "define internal i64 @fn_{f}(ptr noundef %p, i64 noundef %x) #0 {{\n\
             entry:\n\
               %a = alloca %struct.Rec, align 8\n\
               %g0 = getelementptr inbounds %struct.Rec, ptr %a, i64 0, i32 2\n\
               store i64 %x, ptr %g0, align 8, !tbaa !1\n\
               %g1 = getelementptr inbounds %struct.Rec, ptr %p, i64 0, i32 0\n\
               %v0 = load i32, ptr %g1, align 4, !tbaa !1\n\
               %e0 = sext i32 %v0 to i64\n\
               %s0 = add nsw i64 %e0, %x\n\
               %m0 = mul nsw i64 %s0, 3\n\
               %c0 = icmp sgt i64 %m0, 100\n\
               br i1 %c0, label %hot, label %cold\n\
             hot:\n\
               %h0 = xor i64 %m0, 255\n\
               %h1 = lshr i64 %h0, 2\n\
               br label %exit\n\
             cold:\n\
               %l0 = sub nsw i64 %m0, 7\n\
               %l1 = shl i64 %l0, 1\n\
               br label %exit\n\
             exit:\n\
               %res = phi i64 [ %h1, %hot ], [ %l1, %cold ]\n\
               ret i64 %res\n\
             }}"
        );
    }
    ir.push_str("attributes #0 = { nounwind memory(argmem: readwrite) \"target-cpu\"=\"apple-m1\" }\n");
    ir.push_str("!0 = !{!\"root\"}\n!1 = !{!0, !0, i64 0}\n");

    assert!(ir.len() > 1_000_000);
    let t0 = Instant::now();
    let module = parse(&ir).expect("stress module should parse cleanly");
    let elapsed = t0.elapsed();
    assert_eq!(module.functions.len(), num_fns);
    eprintln!(
        "stress test: parsed {:.2} MB ({num_fns} fns) in {:.2} ms",
        ir.len() as f64 / (1024.0 * 1024.0),
        elapsed.as_secs_f64() * 1000.0
    );
}
