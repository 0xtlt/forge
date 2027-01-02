//! Bound independent checks by the caller's job budget. Collect results
//! in input order so neither native link order nor cache keys depend on
//! scheduling. A failed check rejects the entire batch.
use crate::ir_front_end::env_var;
use std::io;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

pub(super) fn workers() -> usize {
    workers_up_to(4)
}

fn workers_up_to(most: usize) -> usize {
    let mut jobs = std::thread::available_parallelism().map_or(1, usize::from);
    for key in ["FORGE_JOBS", "FORGE_THREADS", "BLOOD_JOBS"] {
        if let Some(limit) = env_var(key).and_then(|v| v.parse::<usize>().ok()) {
            jobs = jobs.min(limit);
        }
    }
    jobs.clamp(1, most)
}

pub(super) fn collect<T: Sync, U: Send>(
    items: &[T],
    check: impl Fn(&T) -> Option<U> + Sync,
) -> Option<Vec<U>> {
    let jobs = if items.len() < 8 { 1 } else { workers() };
    collect_on(jobs, items, check)
}

/// How long a search of `PATH` may take before it starts threads.
const PATIENCE: Duration = Duration::from_millis(5);

/// Look into directories of `PATH`, in order, for a search that began at
/// `begun`. Local ones take less time than the start of a few threads. WSL
/// appends those of Windows, where each lookup is a round trip to the host.
/// Such a check waits far more than it computes, so more of them than usual
/// can overlap.
pub(super) fn look_up<T: Sync, U: Send>(
    begun: Instant,
    dirs: &[T],
    check: impl Fn(&T) -> io::Result<U> + Sync,
) -> Vec<io::Result<U>> {
    // Overlapping probes can exhaust descriptors that a serial search
    // would reuse. Retry only after the scoped workers have all exited.
    let probe = |dir: &T| match check(dir) {
        Err(e) if resource_exhausted(&e) => None,
        result => Some(result),
    };
    try_look_up(begun, dirs, probe).unwrap_or_else(|| dirs.iter().map(check).collect())
}

pub(super) fn resource_exhausted(error: &io::Error) -> bool {
    matches!(error.raw_os_error(), Some(libc::EMFILE | libc::ENFILE))
        || error.kind() == io::ErrorKind::WouldBlock
}

fn try_look_up<T: Sync, U: Send>(
    begun: Instant,
    dirs: &[T],
    check: impl Fn(&T) -> Option<U> + Sync,
) -> Option<Vec<U>> {
    let mut found = Vec::with_capacity(dirs.len());
    for (i, dir) in dirs.iter().enumerate() {
        if begun.elapsed() > PATIENCE {
            let rest = &dirs[i..];
            found.extend(collect_on(workers_up_to(16).min(rest.len()), rest, &check)?);
            break;
        }
        found.push(check(dir)?);
    }
    Some(found)
}

fn collect_on<T: Sync, U: Send>(
    jobs: usize,
    items: &[T],
    check: impl Fn(&T) -> Option<U> + Sync,
) -> Option<Vec<U>> {
    if jobs <= 1 {
        return items.iter().map(check).collect();
    }
    let next = AtomicUsize::new(0);
    let work = || {
        let mut results = Vec::new();
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            let Some(item) = items.get(i) else {
                return Some(results);
            };
            results.push((i, check(item)?));
        }
    };
    let mut parts = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 1..jobs {
            handles.push(
                std::thread::Builder::new()
                    .stack_size(16 << 20)
                    .spawn_scoped(scope, work)
                    .ok()?,
            );
        }
        let mut parts = work()?;
        for handle in handles {
            parts.extend(handle.join().ok()??);
        }
        Some(parts)
    })?;
    parts.sort_unstable_by_key(|p| p.0);
    Some(parts.into_iter().map(|(_, item)| item).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checks_are_ordered_and_all_or_nothing() {
        let items: Vec<_> = (0..100).collect();
        assert_eq!(collect(&items, |&i| Some(i)).unwrap(), items);
        assert!(collect(&items, |&i| (i != 27).then_some(i)).is_none());
    }

    #[test]
    fn ordinary_path_errors_do_not_restart_the_search() {
        let errors = [libc::ENOENT, libc::ENOTDIR, libc::EACCES];
        let calls = AtomicUsize::new(0);
        let results = look_up(Instant::now(), &errors, |&errno| {
            calls.fetch_add(1, Ordering::Relaxed);
            Err::<(), _>(io::Error::from_raw_os_error(errno))
        });
        assert_eq!(calls.load(Ordering::Relaxed), errors.len());
        for (result, errno) in results.into_iter().zip(errors) {
            assert_eq!(result.unwrap_err().raw_os_error(), Some(errno));
        }
    }

    #[test]
    fn a_slow_search_overlaps_and_keeps_its_order() {
        let items: Vec<_> = (0..40).collect();
        let caller = std::thread::current().id();
        // The first check uses up the patience. The later ones take longer
        // at the start of the list, so that they end out of order.
        let others = AtomicUsize::new(0);
        let slow = |&i: &u64| {
            std::thread::sleep(PATIENCE + Duration::from_millis((40 - i) / 4));
            if std::thread::current().id() != caller {
                others.fetch_add(1, Ordering::Relaxed);
            }
            Some(i)
        };
        assert_eq!(try_look_up(Instant::now(), &items, slow).unwrap(), items);
        assert_eq!(others.load(Ordering::Relaxed) > 0, workers_up_to(16) > 1);
        let fails = |&i: &u64| slow(&i).filter(|i| *i != 27);
        assert!(try_look_up(Instant::now(), &items, fails).is_none());
        assert_eq!(try_look_up(Instant::now(), &[], slow), Some(Vec::new()));
    }
}
