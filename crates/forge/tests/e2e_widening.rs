mod common;

use std::process::Command;

const KERNEL: &str = r#"
func @kernel(PTR, PTR) -> i64 export {
block0(p: PTR, end: PTR):
  zero = iconst.i64 0
  jump block1(p, zero, zero)
block1(cur: PTR, sum: i64, squares: i64):
  ptr = nonnull.PTR cur
  more = icmp ne ptr, end
  brif more, block2, block3
block2:
  x = load.i32 ptr
  wide = uext.i64 x
  sq = imul wide, wide
  s1 = iadd sum, wide
  s2 = iadd squares, sq
  four = iconst.PTR 4
  next = iadd ptr, four
  jump block1(next, s1, s2)
block3:
  r = bxor sum, squares
  return r
}
"#;

#[test]
fn x86_64_runs_the_packed_widening_reduction() {
    require_cc!();
    if !common::test_triple().starts_with("x86_64") {
        return;
    }
    let ir = KERNEL.replace("PTR", "i64");
    let obj = common::compile_ir(&ir, forge::OptLevel::O3);
    assert!(obj.windows(3).any(|op| op == [0x66, 0x0f, 0xf4]), "missing pmuludq");
    common::run_opt("packed_widening", &ir, r#"
#include <stdint.h>
#include <string.h>

uint64_t kernel(const void *start, const void *end);

int main(void) {
    const uint32_t sample[] = {42, 0xffffffff, 0x80000000, 0x7fffffff, 67, 0x80000000, 99, 0xfffffffe, 2};
    _Alignas(16) unsigned char data[1 + sizeof sample];
    memcpy(data + 1, sample, sizeof sample);
    uint64_t sum = 0, squares = 0;
    for (unsigned n = 0; n <= sizeof sample / sizeof sample[0]; ++n) {
        if (kernel(data + 1, data + 1 + 4 * n) != (sum ^ squares))
            return n + 1;
        if (n < sizeof sample / sizeof sample[0]) {
            uint64_t x = sample[n];
            sum += x;
            squares += x * x;
        }
    }
    return 0;
}
"#, forge::OptLevel::O3);
}

#[test]
fn wasm_simd_runs_both_halves_of_the_widening_reduction() {
    let opts = forge::CompileOptions {
        triple: "wasm32-unknown-unknown".into(),
        opt_level: forge::OptLevel::O3,
        verify: true,
        threads: 1,
        ..Default::default()
    };
    let ir = format!("ptr32\nwasm_simd\n{}", KERNEL.replace("PTR", "i32"));
    let obj = common::compile_ir_with(&ir, &opts);
    for (op, name) in [
        (&[0xfd, 0x00][..], "v128.load"),
        (&[0xfd, 0xca, 0x01][..], "i64x2.extend_high_i32x4_u"),
        (&[0xfd, 0xdf, 0x01][..], "i64x2.extmul_high_i32x4_u"),
    ] {
        assert!(obj.windows(op.len()).any(|x| x == op), "missing {name}");
    }
    let sysroot = Command::new("rustc").args(["--print", "sysroot"]).output().unwrap();
    assert!(sysroot.status.success());
    let sysroot = String::from_utf8(sysroot.stdout).unwrap();
    let lld = std::path::Path::new(sysroot.trim()).join("lib/rustlib").join(forge::Triple::host().text)
        .join("bin").join(format!("rust-lld{}", std::env::consts::EXE_SUFFIX));
    if !lld.is_file() || !Command::new("node").arg("--version").output().is_ok_and(|o| o.status.success()) {
        eprintln!("skipping Wasm execution: rust-lld or Node is unavailable");
        return;
    }
    let dir = common::tmpdir().join(format!("widening-wasm-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let object = dir.join("kernel.o");
    let wasm = dir.join("kernel.wasm");
    std::fs::write(&object, obj).unwrap();
    let link = Command::new(lld).args(["-flavor", "wasm", "--no-entry", "--export=kernel", "--export-memory"])
        .arg(&object).arg("-o").arg(&wasm).output().unwrap();
    assert!(link.status.success(), "{}", String::from_utf8_lossy(&link.stderr));
    let js = r#"
        const assert = require('node:assert/strict');
        const mod = new WebAssembly.Module(require('node:fs').readFileSync(process.argv[1]));
        const { kernel, memory } = new WebAssembly.Instance(mod).exports;
        const data = new DataView(memory.buffer);
        const sample = [42, 0xffffffff, 0x80000000, 0x7fffffff, 67, 0x80000000, 99, 0xfffffffe, 2];
        for (const end of [data.byteLength, data.byteLength - 1]) {
            for (let n = 0; n <= sample.length; ++n) {
                const start = end - 4 * n;
                let sum = 0n, squares = 0n;
                for (let i = 0; i < n; ++i) {
                    data.setUint32(start + 4 * i, sample[i], true);
                    const x = BigInt(sample[i]);
                    sum += x;
                    squares += x * x;
                }
                assert.equal(kernel(start, end), BigInt.asIntN(64, sum ^ squares), `n=${n}, end=${end}`);
            }
        }
    "#;
    let run = Command::new("node").args(["-e", js]).arg(&wasm).output().unwrap();
    assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
    std::fs::remove_dir_all(dir).unwrap();
}
