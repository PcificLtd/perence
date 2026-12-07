//! Run deletion fence: keeps work admitted before `DELETE /v1/cache/run/{id}` from writing the
//! run's caches again after the deletion was acknowledged.
//!
//! A request is admitted, then generates, and only then does a background saver, a blind seal,
//! or the vision index publish what it cached. A deletion that lands in between evicts what is
//! stored at that instant, so a commit that follows it would recreate the run with a fresh
//! lifetime. Every admission therefore takes a [`RunGeneration`] ticket, every deletion stamps
//! its `(tenant, run)` with a newer generation (whether or not anything was stored yet), and
//! every store checks the ticket against the stamp under its own lock just before it commits.
//!
//! The same record is the run's tombstone: for `tombstone_lifetime` after a deletion, newly
//! admitted requests of the run are refused cache access, so nothing the run cached before the
//! deletion is read again either.

use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use crate::ephemeral_blind_cache::MAX_RUN_TTL_SECS;

/// Ticket an admission takes: the fence's deletion count when the request was admitted.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct RunGeneration(u64);

/// What [`RunDeletionFence::admit`] decides for a request of `(tenant, run)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunAdmission {
    /// The run is live; commits must present this ticket.
    Live(RunGeneration),
    /// The run was deleted within the tombstone lifetime: serve the request without caches.
    Deleted,
}

#[derive(Debug)]
struct Deletion {
    /// Generation the deletion advanced the fence to.
    stamp: u64,
    tombstone_until: Instant,
}

#[derive(Debug, Default)]
struct FenceState {
    /// Number of deletions so far; the generation a new admission receives.
    epoch: u64,
    /// Newest stamp pruned so far. A ticket older than it may predate a deletion whose record
    /// is gone, so it is refused (a lost save, never a resurrected run).
    floor: u64,
    runs: HashMap<(String, String), Deletion>,
}

/// Per-`(tenant, run)` deletion generations plus their tombstones. Shared by the HTTP layer
/// (admission and deletion) and every store that commits run-keyed state.
#[derive(Debug)]
pub struct RunDeletionFence {
    tombstone_lifetime: Duration,
    state: Mutex<FenceState>,
}

impl Default for RunDeletionFence {
    /// Tombstones live as long as the longest blind run, [`MAX_RUN_TTL_SECS`].
    fn default() -> Self {
        Self::new(Duration::from_secs(MAX_RUN_TTL_SECS))
    }
}

impl RunDeletionFence {
    /// `tombstone_lifetime` must cover the longest lifetime anything a run caches can have, so
    /// a tombstone outlives every copy the deletion could not reach.
    pub fn new(tombstone_lifetime: Duration) -> Self {
        Self {
            tombstone_lifetime,
            state: Mutex::new(FenceState::default()),
        }
    }

    fn lock(&self) -> MutexGuard<'_, FenceState> {
        // Every mutation leaves the state consistent, so a panicked holder cannot corrupt it.
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Admits a request of `(tenant, run)`: [`RunAdmission::Deleted`] while the run's tombstone
    /// lives, otherwise a ticket for its later commits.
    pub fn admit(&self, tenant: &str, run: &str, now: Instant) -> RunAdmission {
        let state = self.lock();
        match state.runs.get(&(tenant.to_owned(), run.to_owned())) {
            Some(d) if d.tombstone_until > now => RunAdmission::Deleted,
            _ => RunAdmission::Live(RunGeneration(state.epoch)),
        }
    }

    /// Records a deletion of `(tenant, run)`: tickets taken before it no longer commit, and the
    /// run is tombstoned for the tombstone lifetime.
    pub fn delete(&self, tenant: &str, run: &str, now: Instant) {
        let mut state = self.lock();
        state.epoch += 1;
        let stamp = state.epoch;
        state.runs.insert(
            (tenant.to_owned(), run.to_owned()),
            Deletion {
                stamp,
                tombstone_until: now + self.tombstone_lifetime,
            },
        );
    }

    /// Whether a commit for `(tenant, run)` admitted with `generation` may still land: no
    /// deletion of the run happened after it was admitted. Call under the committing store's
    /// lock, after the store's own state is checked, so a deletion either precedes this check
    /// or evicts the committed entry afterwards.
    pub fn admits(&self, tenant: &str, run: &str, generation: RunGeneration) -> bool {
        let state = self.lock();
        generation.0 >= state.floor
            && state
                .runs
                .get(&(tenant.to_owned(), run.to_owned()))
                .is_none_or(|d| d.stamp <= generation.0)
    }

    /// Drops records whose tombstone has expired; returns how many.
    pub fn prune_expired(&self, now: Instant) -> usize {
        let mut state = self.lock();
        let before = state.runs.len();
        let mut floor = state.floor;
        state.runs.retain(|_, d| {
            let keep = d.tombstone_until > now;
            if !keep {
                floor = floor.max(d.stamp);
            }
            keep
        });
        state.floor = floor;
        before - state.runs.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ticket(fence: &RunDeletionFence, tenant: &str, run: &str, now: Instant) -> RunGeneration {
        match fence.admit(tenant, run, now) {
            RunAdmission::Live(generation) => generation,
            RunAdmission::Deleted => panic!("{tenant}/{run} is tombstoned"),
        }
    }

    #[test]
    fn a_deletion_fences_tickets_taken_before_it_even_for_an_empty_run() {
        let now = Instant::now();
        let fence = RunDeletionFence::new(Duration::from_secs(10));
        let before = ticket(&fence, "acme", "r", now);
        let other_run = ticket(&fence, "acme", "r2", now);
        assert!(fence.admits("acme", "r", before));

        fence.delete("acme", "r", now);
        assert!(!fence.admits("acme", "r", before));
        assert!(fence.admits("acme", "r2", other_run));
        assert!(
            fence.admits("globex", "r", before),
            "tenants never share a run"
        );
        assert_eq!(fence.admit("acme", "r", now), RunAdmission::Deleted);

        // After the tombstone, a new admission commits again; the old ticket never does.
        let later = now + Duration::from_secs(10);
        let after = ticket(&fence, "acme", "r", later);
        assert!(fence.admits("acme", "r", after));
        assert!(!fence.admits("acme", "r", before));
    }

    #[test]
    fn pruning_a_tombstone_never_revives_a_ticket_that_predates_it() {
        let now = Instant::now();
        let fence = RunDeletionFence::new(Duration::from_secs(1));
        let before = ticket(&fence, "acme", "r", now);
        fence.delete("acme", "r", now);
        let after = ticket(&fence, "acme", "r2", now);
        assert_eq!(fence.prune_expired(now), 0);
        assert_eq!(fence.prune_expired(now + Duration::from_secs(1)), 1);
        assert!(!fence.admits("acme", "r", before));
        assert!(fence.admits("acme", "r", after));
        assert!(fence.admits("acme", "r2", after));
    }
}
