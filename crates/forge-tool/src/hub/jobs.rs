//! Bounded, dependency-driven module builds. Only the coordinator admits
//! work. A worker never waits for another module while holding a job slot.
use super::*;
use std::cell::RefCell;
use std::io::{self, Write};
use std::sync::{Mutex, mpsc};

#[derive(Default)]
struct Log {
    stdout: Vec<u8>,
    stderr: Vec<u8>,
}

thread_local! {
    // All module diagnostics, including nested compiler output, belong to
    // the current job. Serial composition and linking still report directly.
    static LOG: RefCell<Option<Log>> = const { RefCell::new(None) };
}

fn emit(stdout: &[u8], stderr: &[u8]) -> io::Result<()> {
    LOG.with_borrow_mut(|current| {
        if let Some(log) = current {
            log.stdout.extend_from_slice(stdout);
            log.stderr.extend_from_slice(stderr);
        } else {
            io::stdout().write_all(stdout)?;
            io::stderr().write_all(stderr)?;
        }
        Ok(())
    })
}

pub(crate) fn note(message: std::fmt::Arguments<'_>) {
    let _ = emit(&[], format!("{message}\n").as_bytes());
}

pub(super) fn forward(output: &std::process::Output) -> io::Result<()> {
    emit(&output.stdout, &output.stderr)
}

pub(super) fn forward_to_stderr(output: &std::process::Output) -> io::Result<()> {
    emit(&[], &output.stdout)?;
    emit(&[], &output.stderr)
}

pub(super) fn status(cmd: &mut Command) -> io::Result<std::process::ExitStatus> {
    if !LOG.with_borrow(Option::is_some) {
        return crate::child::status(cmd);
    }
    let output = crate::child::output(cmd)?;
    forward(&output)?;
    Ok(output.status)
}

pub(super) fn limit(flag: Option<&str>) -> Result<usize> {
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    let var = env::var("FORGE_JOBS").ok();
    let Some(value) = flag.or_else(|| var.as_deref().filter(|v| !v.trim().is_empty())) else {
        // Leave room for compiler-internal workers and their memory.
        return Ok(cores.div_ceil(2).min(4));
    };
    crate::power::jobs(value, cores).ok_or_else(|| format!("invalid Hub job count {value:?}").into())
}

/// The Go archive and its C relays are a single product-wide action. Run
/// it as soon as the Go contracts are ready. A native module between two
/// Go packages must build its own contract before that action can start.
pub(super) fn dependencies(project: &Project, plan: &Plan, go: bool) -> Vec<Vec<usize>> {
    let index: BTreeMap<_, _> = plan.order.iter().enumerate().map(|(i, n)| (n, i)).collect();
    let mut deps: Vec<Vec<_>> = plan
        .order
        .iter()
        .map(|n| project.modules[n].deps.iter().map(|d| index[d]).collect())
        .collect();
    if go {
        let group = deps.len();
        let packages: BTreeSet<_> = plan
            .order
            .iter()
            .enumerate()
            .filter_map(|(i, n)| (project.modules[n].lang == "go").then_some(i))
            .collect();
        let mut before = packages.clone();
        for i in (0..group).rev() {
            if before.contains(&i) {
                before.extend(&deps[i]);
            } else if deps[i].iter().any(|d| packages.contains(d)) {
                deps[i].push(group);
            }
        }
        deps.push(packages.into_iter().collect());
    }
    deps
}

pub(super) fn run<T: Send>(
    deps: &[Vec<usize>],
    jobs: usize,
    build: impl Fn(usize, usize) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    let mut pending: Vec<_> = deps.iter().map(Vec::len).collect();
    let mut users = vec![vec![]; deps.len()];
    let mut ready = BTreeSet::new();
    for (i, parents) in deps.iter().enumerate() {
        if parents.is_empty() {
            ready.insert(i);
        }
        for &parent in parents {
            users[parent].push(i);
        }
    }
    let workers = jobs.min(deps.len());
    let mut results = BTreeMap::new();
    let (send, receive) = mpsc::channel::<(usize, usize)>();
    let receive = &Mutex::new(receive);
    let build = &build;
    let completed = &mut results;
    std::thread::scope(move |scope| -> io::Result<()> {
        let (done, finished) = mpsc::channel();
        for _ in 0..workers {
            let done = done.clone();
            std::thread::Builder::new().spawn_scoped(scope, move || {
                loop {
                    let job = receive.lock().unwrap().recv();
                    let Ok((i, active)) = job else { break };
                    LOG.set(Some(Log::default()));
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        build(i, active).map_err(|e| e.to_string())
                    }))
                    .unwrap_or_else(|_| Err("Hub module worker panicked".into()));
                    let log = LOG.take().unwrap();
                    if done.send((i, result, log)).is_err() {
                        break;
                    }
                }
            })?;
        }
        drop(done);
        let mut running = 0;
        let mut failed = false;
        loop {
            while !failed
                && running < workers
                && let Some(i) = ready.pop_first()
            {
                // Count running jobs and the ready jobs admitted alongside
                // this one. Blocked successors consume no compiler budget.
                let active = workers.min(running + 1 + ready.len());
                send.send((i, active)).map_err(io::Error::other)?;
                running += 1;
            }
            if running == 0 {
                break;
            }
            let (i, result, log) = finished.recv().map_err(io::Error::other)?;
            running -= 1;
            failed |= result.is_err();
            completed.insert(i, (result, log));
            if !failed {
                for &user in &users[i] {
                    pending[user] -= 1;
                    if pending[user] == 0 {
                        ready.insert(user);
                    }
                }
            }
        }
        Ok(())
    })?;
    // Drain in plan order, even when a later job finished or failed first.
    let mut ordered = Vec::new();
    for (result, log) in results.into_values() {
        emit(&log.stdout, &log.stderr)?;
        ordered.push(result?);
    }
    if ordered.len() != deps.len() {
        return Err("unresolved Hub module dependencies".into());
    }
    Ok(ordered)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

    #[test]
    fn bounded_workers_release_ready_successors_without_a_layer_barrier() {
        // Job 1 depends on 0. Job 2 is independent but cannot finish until
        // job 1 runs. A pool waiting for a whole layer would stall here.
        let (send, receive) = mpsc::channel();
        let receive = Mutex::new(receive);
        let live = AtomicUsize::new(0);
        let complete = AtomicUsize::new(0);
        let deps = [vec![], vec![0], vec![], vec![1, 2]];
        let result = run(&deps, 2, |i, active| {
            assert_eq!(active, if i == 3 { 1 } else { 2 });
            assert!(live.fetch_add(1, SeqCst) < 2);
            for &dep in &deps[i] {
                assert_ne!(complete.load(SeqCst) & (1 << dep), 0);
            }
            if i == 2 {
                receive
                    .lock()
                    .unwrap()
                    .recv_timeout(std::time::Duration::from_secs(5))?;
            } else if i == 1 {
                send.send(())?;
            }
            complete.fetch_or(1 << i, SeqCst);
            live.fetch_sub(1, SeqCst);
            Ok(i)
        })
        .unwrap();
        assert_eq!(result, [0, 1, 2, 3]);
    }

    #[test]
    fn a_failed_parent_never_releases_its_children() {
        let started = AtomicUsize::new(0);
        let result = run(&[vec![], vec![0], vec![1]], 3, |i, _| -> Result<()> {
            started.fetch_add(1, SeqCst);
            Err(format!("failure {i}").into())
        });
        assert_eq!(result.unwrap_err().to_string(), "failure 0");
        assert_eq!(started.load(SeqCst), 1);
    }
}
