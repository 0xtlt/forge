//! Every interleaving of the hardened remote stack protocol, on a small model.
//!
//! Two threads publish blocks into one page while its owner drains, reuses and
//! retires it. The model has the same steps as `PageDesc::publish` and
//! `PageDesc::drain`, with one shared access in each step. A compare-and-swap can
//! also fail without a reason. The search visits every reachable state.

use std::collections::HashSet;

const BLOCKS: usize = 3;
const THREADS: usize = 2;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Place {
    /// The thread owns the block.
    Live(usize),
    /// The thread runs `publish` for the block.
    Publishing(usize),
    /// The block is in the remote list or in the list that the owner took.
    Returning,
    LocalFree,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Thread {
    Idle,
    /// Has read the head and writes the link next.
    Link {
        block: usize,
        old: usize,
    },
    /// Has written the link and swaps the head next.
    Swap {
        block: usize,
        old: usize,
    },
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
struct State {
    places: [Place; BLOCKS],
    /// Number of the next block from 1, or zero.
    links: [usize; BLOCKS],
    remote: usize,
    pending: usize,
    out: usize,
    threads: [Thread; THREADS],
    /// The page went back to its segment.
    retired: bool,
    /// Blocks that the owner can still serve, to keep the model finite.
    serves: usize,
}

impl State {
    fn start() -> Self {
        State {
            places: [Place::Live(0), Place::Live(1), Place::Live(0)],
            links: [usize::MAX; BLOCKS],
            remote: 0,
            pending: 0,
            out: BLOCKS,
            threads: [Thread::Idle; THREADS],
            retired: false,
            serves: 3,
        }
    }

    fn publish_steps(&self, id: usize, next: &mut Vec<State>) {
        match self.threads[id] {
            Thread::Idle => {
                for block in 0..BLOCKS {
                    if self.places[block] == Place::Live(id) {
                        let mut state = self.clone();
                        state.places[block] = Place::Publishing(id);
                        state.threads[id] = Thread::Link {
                            block,
                            old: self.remote,
                        };
                        next.push(state);
                    }
                }
            }
            Thread::Link { block, old } => {
                assert!(!self.retired, "a thread writes into a page that is gone");
                let mut state = self.clone();
                state.links[block] = old;
                state.threads[id] = Thread::Swap { block, old };
                next.push(state);
            }
            Thread::Swap { block, old } => {
                assert!(!self.retired, "a thread uses a descriptor that is gone");
                let mut failed = self.clone();
                failed.threads[id] = Thread::Link {
                    block,
                    old: self.remote,
                };
                next.push(failed);
                if self.remote == old {
                    let mut state = self.clone();
                    state.remote = block + 1;
                    state.places[block] = Place::Returning;
                    state.threads[id] = Thread::Idle;
                    next.push(state);
                }
            }
        }
    }

    fn owner_steps(&self, next: &mut Vec<State>) {
        if self.retired {
            return;
        }
        if self.pending != 0 {
            let block = self.pending - 1;
            assert_eq!(
                self.places[block],
                Place::Returning,
                "a block is in a list twice"
            );
            let mut state = self.clone();
            state.pending = self.links[block];
            state.links[block] = usize::MAX;
            state.places[block] = Place::LocalFree;
            state.out -= 1;
            next.push(state);
        } else if self.remote != 0 {
            let mut state = self.clone();
            state.pending = self.remote;
            state.remote = 0;
            next.push(state);
        }
        for block in 0..BLOCKS {
            if self.places[block] == Place::LocalFree && self.serves != 0 {
                // The owner serves the block again, and either thread can get it.
                for id in 0..THREADS {
                    let mut state = self.clone();
                    state.places[block] = Place::Live(id);
                    state.out += 1;
                    state.serves -= 1;
                    next.push(state);
                }
            }
        }
        if self.out == 0 {
            let mut state = self.clone();
            state.retired = true;
            next.push(state);
        }
    }

    /// Walks the lists and compares them with the places of the blocks.
    fn check(&self) {
        let mut returning = 0;
        for first in [self.pending, self.remote] {
            let mut id = first;
            while id != 0 {
                assert_eq!(self.places[id - 1], Place::Returning);
                returning += 1;
                assert!(returning <= BLOCKS, "the list is a circle");
                id = self.links[id - 1];
            }
        }
        let count = |wanted: fn(&Place) -> bool| self.places.iter().filter(|p| wanted(p)).count();
        assert_eq!(
            returning,
            count(|place| *place == Place::Returning),
            "a block is lost"
        );
        assert_eq!(self.out + count(|place| *place == Place::LocalFree), BLOCKS);
        if self.retired {
            assert_eq!(count(|place| *place == Place::LocalFree), BLOCKS);
        }
    }
}

#[test]
fn no_interleaving_loses_a_block_or_uses_a_retired_page() {
    let mut seen = HashSet::from([State::start()]);
    let mut open = vec![State::start()];
    let mut retired = 0;
    while let Some(state) = open.pop() {
        state.check();
        let mut next = Vec::new();
        for id in 0..THREADS {
            state.publish_steps(id, &mut next);
        }
        state.owner_steps(&mut next);
        if next.is_empty() {
            assert!(state.retired, "the protocol is stuck: {state:?}");
            retired += 1;
        }
        open.extend(next.into_iter().filter(|state| seen.insert(state.clone())));
    }
    assert!(
        seen.len() > 10_000 && retired > 0,
        "{} states, {retired} ends",
        seen.len()
    );
}
