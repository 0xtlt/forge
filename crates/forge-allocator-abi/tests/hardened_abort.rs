//! Real-OS subprocess crash verification for the `hardened` profile.
//!
//! Each abort scenario spawns this test binary as a child process and verifies
//! that `SystemOs::fatal()` terminates the child abnormally (non-zero exit / signal).
#![cfg(all(unix, feature = "hardened"))]

use forge_allocator_abi::ForgeAlloc;
use forge_allocator_core::{class_stride, size_class, usable_stride};
use std::alloc::{GlobalAlloc, Layout};
use std::process::Command;
use std::sync::{Arc, Barrier};
use std::thread;

static FORGE: ForgeAlloc = ForgeAlloc::new();
const CHILD_ENV: &str = "__FORGE_HARDENED_ABORT_CASE";

fn run_abort_case(case: &str) {
    let exe = std::env::current_exe().expect("current_exe");
    let output = Command::new(exe)
        .arg("--exact")
        .arg("child_abort_dispatcher")
        .arg("--nocapture")
        .env(CHILD_ENV, case)
        .output()
        .expect("spawn child");
    assert!(
        !output.status.success(),
        "case `{case}` was expected to abort, but exited with status {:?}\nstdout: {}\nstderr: {}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
}

#[test]
fn child_abort_dispatcher() {
    let Ok(case) = std::env::var(CHILD_ENV) else {
        return;
    };
    let layout = Layout::from_size_align(64, 8).unwrap();
    let class = size_class(64, 8).unwrap();
    let usable = usable_stride(class_stride(class));
    unsafe {
        match case.as_str() {
            "immediate_double_free" => {
                let p = FORGE.alloc(layout);
                assert!(!p.is_null());
                FORGE.dealloc(p, layout);
                FORGE.dealloc(p, layout);
            }
            "delayed_double_free" => {
                let p = FORGE.alloc(layout);
                let mut others = Vec::new();
                for _ in 0..32 {
                    others.push(FORGE.alloc(layout));
                }
                FORGE.dealloc(p, layout);
                for q in others {
                    FORGE.dealloc(q, layout);
                }
                FORGE.collect_thread(false);
                FORGE.dealloc(p, layout);
            }
            "concurrent_cross_thread_double_free" => {
                let p_addr = FORGE.alloc(layout).addr();
                let barrier = Arc::new(Barrier::new(2));
                let b2 = Arc::clone(&barrier);
                let handle = thread::spawn(move || {
                    b2.wait();
                    FORGE.dealloc(std::ptr::with_exposed_provenance_mut(p_addr), layout);
                });
                barrier.wait();
                FORGE.dealloc(std::ptr::with_exposed_provenance_mut(p_addr), layout);
                let _ = handle.join();
            }
            "interior_pointer_free" => {
                let p = FORGE.alloc(layout);
                assert!(!p.is_null());
                FORGE.dealloc(p.add(1), layout);
            }
            "tail_canary_overwrite_on_free" => {
                let p = FORGE.alloc(layout);
                assert!(!p.is_null());
                let b = p.add(usable).read();
                p.add(usable).write(b ^ 0xFF);
                FORGE.dealloc(p, layout);
            }
            "tail_canary_overwrite_on_realloc" => {
                let p = FORGE.alloc(layout);
                assert!(!p.is_null());
                let b = p.add(usable).read();
                p.add(usable).write(b ^ 0x01);
                let _ = FORGE.realloc(p, layout, 60);
            }
            "large_single_thread_double_free" => {
                let large = Layout::from_size_align(1 << 20, 4096).unwrap();
                let p = FORGE.alloc(large);
                assert!(!p.is_null());
                FORGE.dealloc(p, large);
                FORGE.dealloc(p, large);
            }
            "large_concurrent_double_free" => {
                let large = Layout::from_size_align(1 << 20, 4096).unwrap();
                let p_addr = FORGE.alloc(large).addr();
                assert_ne!(p_addr, 0);
                let barrier = Arc::new(Barrier::new(2));
                let b2 = Arc::clone(&barrier);
                let handle = thread::spawn(move || {
                    b2.wait();
                    FORGE.dealloc(std::ptr::with_exposed_provenance_mut(p_addr), large);
                });
                barrier.wait();
                FORGE.dealloc(std::ptr::with_exposed_provenance_mut(p_addr), large);
                let _ = handle.join();
            }
            other => panic!("unknown abort test case `{other}`"),
        }
    }
}

#[test]
fn immediate_double_free_aborts_process() {
    run_abort_case("immediate_double_free");
}

#[test]
fn delayed_double_free_aborts_process() {
    run_abort_case("delayed_double_free");
}

#[test]
fn concurrent_cross_thread_double_free_aborts_process() {
    run_abort_case("concurrent_cross_thread_double_free");
}

#[test]
fn interior_pointer_free_aborts_process() {
    run_abort_case("interior_pointer_free");
}

#[test]
fn tail_canary_overwrite_on_free_aborts_process() {
    run_abort_case("tail_canary_overwrite_on_free");
}

#[test]
fn tail_canary_overwrite_on_realloc_aborts_process() {
    run_abort_case("tail_canary_overwrite_on_realloc");
}

#[test]
fn large_single_thread_double_free_aborts_process() {
    run_abort_case("large_single_thread_double_free");
}

#[test]
fn large_concurrent_double_free_aborts_process() {
    run_abort_case("large_concurrent_double_free");
}

#[test]
fn recycled_cold_page_does_not_leak_freelist_links_on_real_os() {
    let layout = Layout::from_size_align(64, 8).unwrap();
    let class = size_class(64, 8).unwrap();
    let usable = usable_stride(class_stride(class));
    unsafe {
        let mut ptrs = Vec::with_capacity(8);
        for _ in 0..8 {
            let p = FORGE.alloc(layout);
            assert!(!p.is_null());
            p.write_bytes(0xDD, usable);
            ptrs.push(p);
        }
        for p in ptrs {
            FORGE.dealloc(p, layout);
        }
        FORGE.collect_thread(true);
        let q = FORGE.alloc(layout);
        assert!(!q.is_null());
        let bytes = std::slice::from_raw_parts(q, usable);
        assert!(
            bytes.iter().all(|&b| b == 0),
            "recycled page leaked non-zero bytes on real OS: {:02x?}",
            &bytes[..8]
        );
        FORGE.dealloc(q, layout);
        FORGE.collect_thread(true);
        FORGE.collect_domain(true);
    }
}

#[test]
fn scrubbing_and_quarantine_behavior_on_real_os() {
    let layout = Layout::from_size_align(64, 8).unwrap();
    let class = size_class(64, 8).unwrap();
    let usable = usable_stride(class_stride(class));
    unsafe {
        let p = FORGE.alloc(layout);
        assert!(!p.is_null());
        p.write_bytes(0xA5, usable);
        FORGE.dealloc(p, layout);

        // Quarantine delays immediate reuse.
        let next = FORGE.alloc(layout);
        assert!(!next.is_null());
        assert_ne!(next, p);

        // After draining quarantine while `next` keeps the page active, reallocated `p` must
        // contain no stale secret bytes.
        FORGE.collect_thread(false);
        let reused = FORGE.alloc(layout);
        assert_eq!(reused, p);
        assert!(std::slice::from_raw_parts(reused, usable).iter().all(|&b| b == 0));

        // `alloc_zeroed` on a recycled block must also return all zeros (including link word).
        reused.write_bytes(0x7E, usable);
        FORGE.dealloc(reused, layout);
        FORGE.collect_thread(false);
        let zeroed = FORGE.alloc_zeroed(layout);
        assert_eq!(zeroed, p);
        assert!(std::slice::from_raw_parts(zeroed, 64).iter().all(|&b| b == 0));

        FORGE.dealloc(zeroed, layout);
        FORGE.dealloc(next, layout);
        FORGE.collect_thread(true);
        FORGE.collect_domain(true);
    }
}
