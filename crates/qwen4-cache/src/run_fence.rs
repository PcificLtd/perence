use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use crate::ephemeral_blind_cache::MAX_RUN_TTL_SECS;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct RunGeneration(u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunAdmission {
    Live(RunGeneration),
    Deleted,
}

#[derive(Debug)]
struct Deletion {
    stamp: u64,
    tombstone_until: Instant,
}

const MAX_PRUNED_RUN_FLOORS: usize = 65_536;

#[derive(Debug, Default)]
struct FenceState {
    epoch: u64,
    floor: u64,
    pruned_floors: HashMap<(String, String), u64>,
    runs: HashMap<(String, String), Deletion>,
}

#[derive(Debug)]
pub struct RunDeletionFence {
    tombstone_lifetime: Duration,
    state: Mutex<FenceState>,
}

impl Default for RunDeletionFence {
    fn default() -> Self {
        Self::new(Duration::from_secs(MAX_RUN_TTL_SECS))
    }
}

impl RunDeletionFence {
    pub fn new(tombstone_lifetime: Duration) -> Self {
        Self {
            tombstone_lifetime,
            state: Mutex::new(FenceState::default()),
        }
    }

    fn lock(&self) -> MutexGuard<'_, FenceState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub fn admit(&self, tenant: &str, run: &str, now: Instant) -> RunAdmission {
        let state = self.lock();
        match state.runs.get(&(tenant.to_owned(), run.to_owned())) {
            Some(d) if d.tombstone_until > now => RunAdmission::Deleted,
            _ => RunAdmission::Live(RunGeneration(state.epoch)),
        }
    }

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

    pub fn admits(&self, tenant: &str, run: &str, generation: RunGeneration) -> bool {
        let state = self.lock();
        if generation.0 < state.floor {
            return false;
        }
        let key = (tenant.to_owned(), run.to_owned());
        if state
            .pruned_floors
            .get(&key)
            .is_some_and(|&run_floor| generation.0 < run_floor)
        {
            return false;
        }
        state.runs.get(&key).is_none_or(|d| d.stamp <= generation.0)
    }

    pub fn prune_expired(&self, now: Instant) -> usize {
        let mut state = self.lock();
        let before = state.runs.len();
        let mut expired = Vec::new();
        state.runs.retain(|key, d| {
            let keep = d.tombstone_until > now;
            if !keep {
                expired.push((key.clone(), d.stamp));
            }
            keep
        });
        for (key, stamp) in expired {
            if state.pruned_floors.len() >= MAX_PRUNED_RUN_FLOORS
                && !state.pruned_floors.contains_key(&key)
            {
                state.floor = state.floor.max(stamp);
            } else {
                state
                    .pruned_floors
                    .entry(key)
                    .and_modify(|f| *f = (*f).max(stamp))
                    .or_insert(stamp);
            }
        }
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

    #[test]
    fn pruning_an_expired_tombstone_does_not_poison_unrelated_live_runs_or_tenants() {
        let now = Instant::now();
        let fence = RunDeletionFence::new(Duration::from_secs(1));
        let globex_live = ticket(&fence, "globex", "live", now);
        let acme_other = ticket(&fence, "acme", "other", now);
        let acme_deleted_old = ticket(&fence, "acme", "dead", now);

        fence.delete("acme", "dead", now);
        assert_eq!(fence.prune_expired(now + Duration::from_secs(1)), 1);

        assert!(!fence.admits("acme", "dead", acme_deleted_old));
        assert!(
            fence.admits("globex", "live", globex_live),
            "pruning acme/dead must not poison unrelated tenant globex/live"
        );
        assert!(
            fence.admits("acme", "other", acme_other),
            "pruning acme/dead must not poison unrelated run acme/other"
        );
    }
}
