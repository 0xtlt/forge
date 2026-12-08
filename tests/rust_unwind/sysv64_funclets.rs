// Unwinding through and catching inside `extern "sysv64"` /
// `extern "sysv64-unwind"` functions. On x86_64-pc-windows-msvc, the parent
// uses the SysV64 calling convention while its cleanup and catch funclets
// must use the Win64 calling convention expected by `__CxxFrameHandler3`.
#[cfg(target_arch = "x86_64")]
mod imp {
    struct Guard {
        tag: &'static str,
        val: u64,
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            println!("drop {}={}", self.tag, self.val);
        }
    }

    #[inline(never)]
    fn maybe_panic(x: u64) -> u64 {
        let _g = Guard { tag: "leaf", val: x };
        if x == 0 {
            panic!("sysv boom");
        }
        x.wrapping_mul(3)
    }

    #[inline(never)]
    extern "sysv64-unwind" fn unwind_through_sysv(
        a: u64,
        b: u64,
        c: u64,
        d: u64,
        e: u64,
        f: u64,
    ) -> u64 {
        let _g1 = Guard { tag: "sysv-outer", val: a + b };
        let _g2 = Guard { tag: "sysv-inner", val: c + d };
        let r = maybe_panic(e);
        r + a + b + c + d + f
    }

    #[inline(never)]
    extern "sysv64" fn catch_in_sysv(
        a: u64,
        b: u64,
        c: u64,
        d: u64,
        e: u64,
        f: u64,
    ) -> u64 {
        let _g = Guard { tag: "catch-frame", val: a + f };
        match std::panic::catch_unwind(|| unwind_through_sysv(a, b, c, d, e, f)) {
            Ok(v) => v + 1,
            Err(_) => a + b + c + d + f + 1000,
        }
    }

    pub fn run() {
        std::panic::set_hook(Box::new(|info| {
            let msg = info.payload_as_str().unwrap_or("?");
            eprintln!("panicked: {msg}");
        }));
        let ok = catch_in_sysv(
            std::hint::black_box(1),
            std::hint::black_box(2),
            std::hint::black_box(3),
            std::hint::black_box(4),
            std::hint::black_box(5),
            std::hint::black_box(6),
        );
        println!("ok={ok}");
        let caught = catch_in_sysv(
            std::hint::black_box(10),
            std::hint::black_box(20),
            std::hint::black_box(30),
            std::hint::black_box(40),
            std::hint::black_box(0),
            std::hint::black_box(60),
        );
        println!("caught={caught}");
    }
}

#[cfg(not(target_arch = "x86_64"))]
mod imp {
    pub fn run() {
        println!("skip non-x86_64");
    }
}

fn main() {
    imp::run();
}
