//! Bound independent checks by the caller's job budget. Collect results
//! in input order so neither native link order nor cache keys depend on
//! scheduling. A failed check rejects the entire batch.
use crate::ir_front_end::env_var;
use std::sync::atomic::{AtomicUsize, Ordering};

pub(super) fn workers() -> usize {
    let mut jobs = std::thread::available_parallelism().map_or(1, usize::from);
    for key in ["FORGE_JOBS", "FORGE_THREADS", "BLOOD_JOBS"] {
        if let Some(limit) = env_var(key).and_then(|v| v.parse::<usize>().ok()) {
            jobs = jobs.min(limit);
        }
    }
    jobs.clamp(1, 4)
}

pub(super) fn collect<T: Sync, U: Send>(
    items: &[T],
    check: impl Fn(&T) -> Option<U> + Sync,
) -> Option<Vec<U>> {
    let jobs = if items.len() < 8 { 1 } else { workers() };
    if jobs == 1 {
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
}
