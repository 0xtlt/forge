//! Pre-allocation scheduling of hot integer code: the same programs give the
//! same results with the scheduler on and with `FORGE_NO_INT_SCHED=1` (the
//! test runs itself again in a child process with the variable set).

mod common;

use std::process::Command;

/// Two independent chains of dependent table lookups per iteration, one
/// after the other (the scheduler interleaves them), then a store, a
/// compare and a select.
const IR: &str = r#"
func @mix(i64, i64, i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64, v3: i64, v4: i64):
  v5 = iconst.i64 0
  jump block1(v5, v5)
block1(v6: i64, v7: i64):
  v8 = icmp ult v6, v4
  brif v8, block2, block3
block2:
  v9 = iconst.i64 3
  v21 = iconst.i64 255
  v10 = ishl v6, v9
  v11 = iadd v0, v10
  v12 = load.i64 v11
  v40 = band v12, v21
  v41 = ishl v40, v9
  v42 = iadd v2, v41
  v43 = load.i64 v42
  v44 = band v43, v21
  v45 = ishl v44, v9
  v46 = iadd v2, v45
  v26 = load.i64 v46
  v13 = iadd v1, v10
  v14 = load.i64 v13
  v15 = iconst.i64 0x9e3779b97f4a7c15
  v16 = imul v14, v15
  v50 = band v16, v21
  v51 = ishl v50, v9
  v52 = iadd v2, v51
  v53 = load.i64 v52
  v54 = bxor v53, v14
  v55 = band v54, v21
  v56 = ishl v55, v9
  v57 = iadd v2, v56
  v29 = load.i64 v57
  v30 = iadd v26, v29
  v31 = iadd v3, v10
  store v30, v31
  v32 = icmp ult v26, v29
  v33 = select v32, v26, v29
  v34 = iadd v7, v33
  v35 = iconst.i64 1
  v36 = iadd v6, v35
  jump block1(v36, v34)
block3:
  return v7
}
"#;

const C: &str = r#"
#include <stdio.h>
#include <stdint.h>
int64_t mix(const uint64_t *, const uint64_t *, const uint64_t *, uint64_t *, int64_t);
static uint64_t a[1000], b[1000], t[256], out[1000], ref[1000];
int main(void) {
  uint64_t s = 88172645463325252ull;
  for (int i = 0; i < 1000; i++) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; a[i] = s; s ^= s << 13; s ^= s >> 7; s ^= s << 17; b[i] = s; }
  for (int i = 0; i < 256; i++) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; t[i] = s; }
  uint64_t want = 0;
  for (int i = 0; i < 1000; i++) {
    uint64_t h = t[t[a[i] & 255] & 255];
    uint64_t m = b[i] * 0x9e3779b97f4a7c15ull;
    uint64_t g = t[(t[m & 255] ^ b[i]) & 255];
    ref[i] = h + g;
    want += h < g ? h : g;
  }
  uint64_t got = (uint64_t)mix(a, b, t, out, 1000);
  int same = 1;
  for (int i = 0; i < 1000; i++) same &= out[i] == ref[i];
  printf("%llx %d\n", (unsigned long long)got, got == want && same);
  return 0;
}
"#;

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100000001b3))
}

#[test]
fn same_results_with_and_without_int_sched() {
    require_cc!();
    let mut report = String::new();
    for opt in [forge::OptLevel::O0, forge::OptLevel::O2] {
        let out = common::run_opt("int_sched", IR, C, opt);
        assert!(out.ends_with(" 1\n"), "{opt:?}: {out}");
        let code = fnv(&common::compile_ir(IR, opt));
        report.push_str(&format!("{opt:?} {out}{opt:?} code {code:x}\n"));
    }
    if std::env::var_os("FORGE_INT_SCHED_CHILD").is_some() {
        println!("<<{report}>>");
        return;
    }
    let child = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "same_results_with_and_without_int_sched", "--nocapture", "--test-threads=1"])
        .env("FORGE_INT_SCHED_CHILD", "1")
        .env("FORGE_NO_INT_SCHED", "1")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&child.stdout);
    assert!(child.status.success(), "{stdout}\n{}", String::from_utf8_lossy(&child.stderr));
    let off = stdout.split("<<").nth(1).and_then(|s| s.split(">>").next()).expect("child report");
    let results = |r: &str| r.lines().filter(|l| !l.contains(" code ")).map(str::to_owned).collect::<Vec<_>>();
    assert_eq!(results(&report), results(off));
    // The scheduler changed the code (on AArch64 targets, unless turned
    // off for the whole run).
    if common::aarch64() && std::env::var("FORGE_NO_INT_SCHED").as_deref() != Ok("1") {
        assert_ne!(report, off, "scheduling changed nothing");
    }
}
