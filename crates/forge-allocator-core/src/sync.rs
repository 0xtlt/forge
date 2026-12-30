//! The two primitives that the engine builds on.

use crate::os::OsPlatform;
use core::sync::atomic::{AtomicU32, Ordering};

/// Spins before it lets other threads run.
const SPINS: u32 = 64;

/// A lock for a few instructions.
///
/// The closures given to [`with`](Lock::with) never call the operating system
/// and never take another lock.
#[derive(Default)]
pub struct Lock(AtomicU32);

impl Lock {
    /// An open lock.
    pub const fn new() -> Self {
        Self(AtomicU32::new(0))
    }

    /// Skip optional work if another thread owns the lock.
    #[inline]
    pub(crate) fn try_with<R>(&self, body: impl FnOnce() -> R) -> Option<R> {
        self.0
            .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
            .ok()?;
        let result = body();
        self.0.store(0, Ordering::Release);
        Some(result)
    }

    /// Opportunistic sweeps skip busy queues. Explicit collections wait.
    #[inline]
    pub(crate) fn for_collection<T>(
        &self,
        os: &impl OsPlatform,
        wait: bool,
        body: impl FnOnce() -> *mut T,
    ) -> *mut T {
        if wait {
            self.with(os, body)
        } else {
            self.try_with(body).unwrap_or(core::ptr::null_mut())
        }
    }

    /// Runs `body` while no other thread is inside.
    #[inline]
    pub fn with<R>(&self, os: &impl OsPlatform, body: impl FnOnce() -> R) -> R {
        if self
            .0
            .compare_exchange_weak(0, 1, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            self.contended(os);
        }
        let result = body();
        self.0.store(0, Ordering::Release);
        result
    }

    #[cold]
    #[inline(never)]
    fn contended(&self, os: &impl OsPlatform) {
        let mut spins = 0;
        loop {
            if self.0.load(Ordering::Relaxed) == 0
                && self
                    .0
                    .compare_exchange_weak(0, 1, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok()
            {
                return;
            }
            spins += 1;
            if spins % SPINS == 0 {
                os.yield_now();
            } else {
                core::hint::spin_loop();
            }
        }
    }
}

const EMPTY: u32 = 0;
const RUNNING: u32 = 1;
const READY: u32 = 2;
const FAILED: u32 = 3;

/// Runs one initializer once.
///
/// The initializer must not start itself again. The states only move forward, and the last one can
/// be a failure.
#[derive(Default)]
pub struct Once(AtomicU32);

impl Once {
    /// A state whose initializer did not run.
    pub const fn new() -> Self {
        Self(AtomicU32::new(EMPTY))
    }

    /// Whether the initializer ended with success.
    #[inline(always)]
    pub fn is_ready(&self) -> bool {
        self.0.load(Ordering::Acquire) == READY
    }

    /// Runs `init` if this is the first call, and waits for it otherwise.
    #[cold]
    #[inline(never)]
    pub fn call(&self, wait: impl Fn(), init: impl FnOnce() -> bool) -> bool {
        match self
            .0
            .compare_exchange(EMPTY, RUNNING, Ordering::Acquire, Ordering::Acquire)
        {
            Ok(_) => {
                let state = if init() { READY } else { FAILED };
                self.0.store(state, Ordering::Release);
                state == READY
            }
            Err(mut state) => {
                while state == RUNNING {
                    wait();
                    state = self.0.load(Ordering::Acquire);
                }
                state == READY
            }
        }
    }
}
