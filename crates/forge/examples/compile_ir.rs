//! Compiles a module dumped by the rustc plugin (`FORGE_DUMP_MODULE=1`, the
//! text between two `; ===== module` lines; with `FORGE_LTO=1` that is the
//! whole program) the way the plugin does, to profile the backend without
//! rustc around it.
//!
//! `cargo run --release -p forge --example compile_ir -- module.ir [reps] [--whole-program] [--triple T] [-o out.o]`
//!
//! With `FORGE_TIME=1` each repetition prints the wall time of its phases.
//! The last line gives the minimum wall time and CPU time (user + system,
//! all threads) of a compilation.
use std::time::Instant;

fn user_cpu() -> f64 {
    #[cfg(unix)]
    {
        #[repr(C)]
        struct Timeval { sec: i64, usec: i32, _pad: i32 }
        #[repr(C)]
        struct Rusage { utime: Timeval, stime: Timeval, rest: [i64; 14] }
        unsafe extern "C" { fn getrusage(who: i32, usage: *mut Rusage) -> i32; }
        let mut r = Rusage { utime: Timeval { sec: 0, usec: 0, _pad: 0 }, stime: Timeval { sec: 0, usec: 0, _pad: 0 }, rest: [0; 14] };
        unsafe { getrusage(0, &mut r) };
        r.utime.sec as f64 + r.utime.usec as f64 * 1e-6 + r.stime.sec as f64 + r.stime.usec as f64 * 1e-6
    }
    #[cfg(windows)]
    {
        use std::ffi::c_void;
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut c_void;
            fn GetProcessTimes(p: *mut c_void, c: *mut u64, e: *mut u64, k: *mut u64, u: *mut u64) -> i32;
        }
        let (mut c, mut e, mut k, mut u) = (0, 0, 0, 0);
        assert_ne!(unsafe { GetProcessTimes(GetCurrentProcess(), &mut c, &mut e, &mut k, &mut u) }, 0);
        (k + u) as f64 * 1e-7
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let text = std::fs::read_to_string(&args[1]).expect("cannot read the module");
    let reps: usize = args.get(2).and_then(|r| r.parse().ok()).unwrap_or(3);
    let out = args.iter().position(|a| a == "-o").and_then(|i| args.get(i + 1));
    let triple = args.iter().position(|a| a == "--triple").and_then(|i| args.get(i + 1));
    let mut module = forge::ir::parse::parse_module(&text).expect("parse error");
    module.decls.whole_program = args.iter().any(|a| a == "--whole-program");
    let opts = forge::CompileOptions {
        triple: triple.cloned().unwrap_or_else(|| "arm64-apple-macosx11.0.0".to_string()),
        opt_level: forge::OptLevel::O3,
        verify: false,
        threads: 0,
        function_sections: false,
        import_redirects: Vec::new(),
        system_alloc: None,
        private_statics: Vec::new(),
        inline_policy: Default::default(),
        tls: Default::default(),
        frame_pointers: Default::default(),
        static_reloc: false,
        no_unique_section_names: false,
        fold_identical: true,
        pgo: Default::default(),
        fast_o0: false,
        relocatable_jump_tables: false,
    };
    let (mut wall, mut cpu) = (f64::MAX, f64::MAX);
    let mut object = Vec::new();
    for _ in 0..reps {
        let m = module.clone();
        let (t, c) = (Instant::now(), user_cpu());
        object = forge::compile_module(m, &opts).expect("compilation failed");
        wall = wall.min(t.elapsed().as_secs_f64());
        cpu = cpu.min(user_cpu() - c);
    }
    if let Some(out) = out {
        std::fs::write(out, &object).expect("cannot write the object");
    }
    println!("{} functions, object {} bytes: wall {:.1} ms, cpu {:.1} ms", module.defined_funcs().count(), object.len(), wall * 1e3, cpu * 1e3);
}
