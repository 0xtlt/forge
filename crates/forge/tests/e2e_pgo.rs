//! Native Forge PGO profile flushing (`.fprof`): exact counter serialization
//! across stack snapshot chunk boundaries and concurrent thread teardown.

mod common;

use forge::ir::pgo::PgoProfile;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

fn make_n_counter_ir(n: usize) -> String {
    let mut ir = String::with_capacity(n * 64);
    for i in 0..n {
        writeln!(ir, "func @pgo_fn_{i}(i64) -> i64 export {{\nblock0(v0: i64):\n  c1 = iconst.i64 1\n  v1 = iadd v0, c1\n  return v1\n}}").unwrap();
    }
    ir
}

fn build_pgo(triple: &str, cc_args: &[String], extra: &[&str], ir: &str, c_src: &str, prof_dir: &Path, tag: &str) -> common::Driver {
    let opts = forge::CompileOptions {
        opt_level: forge::OptLevel::O2,
        verify: true,
        threads: 1,
        triple: triple.into(),
        pgo: forge::PgoMode::Gen { output_path: prof_dir.to_string_lossy().into_owned(), atomic: false },
        ..common::options()
    };
    let mut flags: Vec<&str> = cc_args.iter().map(String::as_str).collect();
    flags.extend_from_slice(extra);
    common::build_driver_for(tag, ir, c_src, &opts, &flags)
}

fn fprof_files(dir: &Path) -> Vec<PathBuf> {
    let mut out: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "fprof"))
        .collect();
    out.sort();
    out
}

#[test]
fn pgo_flush_chunk_boundaries_exact() {
    require_cc!();
    let pid = std::process::id();
    for (triple, cc_args) in common::run_targets() {
        for &n in &[1usize, 512, 513, 1050] {
            let prof_dir = common::tmpdir().join(format!("pgo-chunks-{triple}-{n}-{pid}"));
            let _ = std::fs::remove_dir_all(&prof_dir);
            std::fs::create_dir_all(&prof_dir).unwrap();
            let (mid, last) = (n / 2, n - 1);
            let c_src = if n == 1 {
                "#include <stdint.h>\nint64_t pgo_fn_0(int64_t);\nint main(void){int64_t s=0;for(int i=0;i<5;i++)s+=pgo_fn_0(i);return s==15?0:1;}\n".into()
            } else {
                format!(
                    "#include <stdint.h>\nint64_t pgo_fn_0(int64_t), pgo_fn_{mid}(int64_t), pgo_fn_{last}(int64_t);\n\
                     int main(void){{int64_t s=0;for(int i=0;i<3;i++)s+=pgo_fn_0(i);for(int i=0;i<5;i++)s+=pgo_fn_{mid}(i);for(int i=0;i<7;i++)s+=pgo_fn_{last}(i);return s==49?0:1;}}\n"
                )
            };
            let tag = format!("pgo-chunk-{triple}-{n}-{pid}");
            let drv = build_pgo(&triple, &cc_args, &[], &make_n_counter_ir(n), &c_src, &prof_dir, &tag);
            let out = drv.run_output(&[], &[("FORGE_PGO_GEN_OUT", prof_dir.as_os_str())]);
            assert!(out.status.success(), "{tag}: {}", String::from_utf8_lossy(&out.stderr));
            let files = fprof_files(&prof_dir);
            assert_eq!(files.len(), 1, "{tag}: {files:?}");
            let profile = PgoProfile::read_bytes(&std::fs::read(&files[0]).unwrap()).unwrap_or_else(|e| panic!("{tag}: {e}"));
            assert_eq!(profile.len(), n, "{tag}");
            let count_of = |name: &str| profile.iter().find(|f| f.name == name).unwrap_or_else(|| panic!("{tag}: missing {name}")).counters[0];
            if n == 1 {
                assert_eq!(count_of("pgo_fn_0"), 5, "{tag}");
            } else {
                assert_eq!((count_of("pgo_fn_0"), count_of(&format!("pgo_fn_{mid}")), count_of(&format!("pgo_fn_{last}"))), (3, 5, 7), "{tag}");
                if n > 3 {
                    assert_eq!(count_of("pgo_fn_1"), 0, "{tag}");
                }
            }
            let _ = std::fs::remove_dir_all(&prof_dir);
        }
    }
}

#[cfg(unix)]
#[test]
fn pgo_flush_concurrent_thread_teardown_checksum_valid() {
    require_cc!();
    let pid = std::process::id();
    let n_funcs = 600usize;
    let ir = make_n_counter_ir(n_funcs) + r#"
func @spin_work(i64) -> i64 export {
block0(x: i64):
  v0 = iconst.i64 0
  c256 = iconst.i64 256
  c1 = iconst.i64 1
  c0 = iconst.i64 0
  c3 = iconst.i64 3
  c5 = iconst.i64 5
  jump block1(v0, x)
block1(i: i64, acc: i64):
  v1 = icmp ult i, c256
  brif v1, block2, block5
block2:
  v2 = band acc, c1
  v3 = icmp eq v2, c0
  brif v3, block3, block4
block3:
  v4 = iadd acc, c3
  jump block6(v4)
block4:
  v5 = imul acc, c5
  v6 = iadd v5, c1
  jump block6(v6)
block6(next_acc: i64):
  v7 = iadd i, c1
  jump block1(v7, next_acc)
block5:
  return acc
}
"#;
    let c_src = r#"
#include <pthread.h>
#include <stdint.h>
#include <unistd.h>
int64_t spin_work(int64_t), pgo_fn_0(int64_t), pgo_fn_511(int64_t), pgo_fn_512(int64_t), pgo_fn_599(int64_t);
static volatile int64_t sink = 0;
static volatile int started = 0;
static void *worker(void *arg) {
  (void)arg;
  int64_t x = 1;
  for (;;) { x = pgo_fn_599(pgo_fn_512(pgo_fn_511(pgo_fn_0(spin_work(x))))); sink = x; started = 1; }
}
int main(void) {
  pthread_t th;
  if (pthread_create(&th, 0, worker, 0) != 0) return 2;
  pthread_detach(th);
  for (int i = 0; i < 5000 && !started; i++) usleep(1000);
  return 0;
}
"#;
    for (triple, cc_args) in common::run_targets() {
        let prof_dir = common::tmpdir().join(format!("pgo-race-{triple}-{pid}"));
        let _ = std::fs::remove_dir_all(&prof_dir);
        std::fs::create_dir_all(&prof_dir).unwrap();
        let tag = format!("pgo-race-{triple}-{pid}");
        let drv = build_pgo(&triple, &cc_args, &["-pthread"], &ir, c_src, &prof_dir, &tag);
        let runs = 15usize;
        for r in 0..runs {
            let out = drv.run_output(&[], &[("FORGE_PGO_GEN_OUT", prof_dir.as_os_str())]);
            assert!(out.status.success(), "{tag} run {r}: {}", String::from_utf8_lossy(&out.stderr));
        }
        let files = fprof_files(&prof_dir);
        assert_eq!(files.len(), runs, "{tag}");
        for path in &files {
            let profile = PgoProfile::read_bytes(&std::fs::read(path).unwrap()).unwrap_or_else(|e| panic!("{tag}: {}: {e}", path.display()));
            assert_eq!(profile.len(), n_funcs + 1);
            assert!(profile.iter().find(|f| f.name == "spin_work").unwrap().counters.iter().any(|&c| c > 0), "{tag}: {}", path.display());
        }
        let _ = std::fs::remove_dir_all(&prof_dir);
    }
}
