use inkling2_core::Gb10L2Policy;
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum L2Phase {
    Prefill,
    Mixed,
    SoloDecode,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct L2Snapshot {
    pub persisted_bytes: usize,
    pub l2_persist_mib: f64,
    pub requested_mib: f64,
    pub include_routers: bool,
    pub include_controllers: bool,
    pub include_norms: bool,
    pub include_experts: bool,
    pub releases: u64,
    pub restores: u64,
}

impl Default for L2Snapshot {
    fn default() -> Self {
        Self {
            persisted_bytes: 0,
            l2_persist_mib: 0.0,
            requested_mib: 0.0,
            include_routers: false,
            include_controllers: false,
            include_norms: false,
            include_experts: false,
            releases: 0,
            restores: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct L2Arena {
    requested_bytes: usize,
    current: Gb10L2Policy,
    releases: u64,
    restores: u64,
}

impl L2Arena {
    pub fn new(requested_mib: f64) -> Self {
        let requested_bytes = if requested_mib.is_finite() && requested_mib > 0.0 {
            (requested_mib * 1024.0 * 1024.0) as usize
        } else {
            0
        };
        Self {
            requested_bytes,
            current: Gb10L2Policy::prefill(),
            releases: 0,
            restores: 0,
        }
    }

    pub fn from_bytes(requested_bytes: usize) -> Self {
        Self {
            requested_bytes,
            current: Gb10L2Policy::prefill(),
            releases: 0,
            restores: 0,
        }
    }

    pub fn requested_bytes(&self) -> usize {
        self.requested_bytes
    }

    pub fn current(&self) -> Gb10L2Policy {
        self.current
    }

    pub fn persisted_bytes(&self) -> usize {
        self.current.persisted_bytes
    }

    pub fn persisted_mib(&self) -> f64 {
        self.current.persisted_bytes as f64 / (1024.0 * 1024.0)
    }

    pub fn decide(&mut self, phase: L2Phase) -> Gb10L2Policy {
        let next = match phase {
            L2Phase::Prefill => Gb10L2Policy::prefill(),
            L2Phase::Mixed => Gb10L2Policy::mixed(),
            L2Phase::SoloDecode => Gb10L2Policy::solo_decode(self.requested_bytes),
        };
        debug_assert!(next.validate().is_ok());
        let was = self.current.persisted_bytes;
        let now = next.persisted_bytes;
        if was == 0 && now > 0 {
            self.restores += 1;
        } else if was > 0 && now == 0 {
            self.releases += 1;
        }
        self.current = next;
        next
    }

    pub fn snapshot(&self) -> L2Snapshot {
        L2Snapshot {
            persisted_bytes: self.current.persisted_bytes,
            l2_persist_mib: self.persisted_mib(),
            requested_mib: self.requested_bytes as f64 / (1024.0 * 1024.0),
            include_routers: self.current.include_routers,
            include_controllers: self.current.include_controllers,
            include_norms: self.current.include_norms,
            include_experts: self.current.include_experts,
            releases: self.releases,
            restores: self.restores,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefill_and_mixed_pin_zero_mebibytes() {
        let mut arena = L2Arena::new(8.0);
        assert_eq!(arena.decide(L2Phase::Prefill).persisted_bytes, 0);
        assert_eq!(arena.decide(L2Phase::Mixed).persisted_bytes, 0);
        assert_eq!(arena.persisted_mib(), 0.0);
        let snap = arena.snapshot();
        assert!(!snap.include_experts);
        assert_eq!(snap.l2_persist_mib, 0.0);
    }

    #[test]
    fn solo_decode_pins_clamped_arena_routers_controllers_norms_only() {
        let mut arena = L2Arena::new(64.0);
        let policy = arena.decide(L2Phase::SoloDecode);
        assert_eq!(policy.persisted_bytes, 8 * 1024 * 1024);
        assert!(policy.include_routers);
        assert!(policy.include_controllers);
        assert!(policy.include_norms);
        assert!(!policy.include_experts);
        assert_eq!(arena.persisted_mib(), 8.0);
        assert!(policy.validate().is_ok());

        let mut small = L2Arena::new(4.0);
        assert_eq!(
            small.decide(L2Phase::SoloDecode).persisted_bytes,
            4 * 1024 * 1024
        );
        assert_eq!(small.persisted_mib(), 4.0);
    }

    #[test]
    fn zero_request_never_persists_even_in_solo_decode() {
        let mut arena = L2Arena::new(0.0);
        assert_eq!(arena.decide(L2Phase::SoloDecode).persisted_bytes, 0);
        assert_eq!(arena.snapshot().restores, 0);
        assert_eq!(arena.snapshot().releases, 0);
    }

    #[test]
    fn releases_and_restores_stay_balanced_across_phases() {
        let mut arena = L2Arena::new(8.0);
        arena.decide(L2Phase::SoloDecode);
        arena.decide(L2Phase::SoloDecode);
        arena.decide(L2Phase::Prefill);
        arena.decide(L2Phase::Mixed);
        arena.decide(L2Phase::SoloDecode);
        arena.decide(L2Phase::Prefill);
        let snap = arena.snapshot();
        assert_eq!(snap.restores, 2);
        assert_eq!(snap.releases, 2);
        assert_eq!(arena.persisted_mib(), 0.0);
    }

    #[test]
    fn from_bytes_and_negative_requests_clamp_to_zero() {
        let mut arena = L2Arena::from_bytes(2 * 1024 * 1024);
        assert_eq!(
            arena.decide(L2Phase::SoloDecode).persisted_bytes,
            2 * 1024 * 1024
        );
        let mut neg = L2Arena::new(-3.0);
        assert_eq!(neg.requested_bytes(), 0);
        assert_eq!(neg.decide(L2Phase::SoloDecode).persisted_bytes, 0);
    }
}
