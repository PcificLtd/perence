use inkling2_core::{
    BwContentionGate, Gb10GreenCtxLadder, STREAMING_WINDOW_BYTES, plan_gb10_split,
};
use serde::Serialize;

pub const AVAILABLE_GREEN_PAIRS: [&str; 2] = ["32/16", "40/8"];

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GreenSnapshot {
    pub enabled: bool,
    pub ladder: String,
    pub compute_sms: usize,
    pub decode_sms: usize,
    pub streaming_window_bytes: usize,
    pub gate_enabled: bool,
    pub transitions: u64,
}

impl Default for GreenSnapshot {
    fn default() -> Self {
        Self {
            enabled: false,
            ladder: Gb10GreenCtxLadder::FULL_GPU.label().to_string(),
            compute_sms: 48,
            decode_sms: 0,
            streaming_window_bytes: 0,
            gate_enabled: false,
            transitions: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GreenCtxScheduler {
    enabled: bool,
    current: Gb10GreenCtxLadder,
    transitions: u64,
}

impl GreenCtxScheduler {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            current: Gb10GreenCtxLadder::FULL_GPU,
            transitions: 0,
        }
    }

    pub fn current(&self) -> Gb10GreenCtxLadder {
        self.current
    }

    pub fn decide(
        &mut self,
        prefill_remaining_tokens: usize,
        decode_global_kv_bytes: usize,
        has_vision_work: bool,
        has_concurrent_decode: bool,
    ) -> Gb10GreenCtxLadder {
        let next = if self.enabled {
            plan_gb10_split(
                prefill_remaining_tokens,
                decode_global_kv_bytes,
                has_vision_work,
                has_concurrent_decode,
            )
        } else {
            Gb10GreenCtxLadder::FULL_GPU
        };
        self.observe(next);
        next
    }

    pub fn observe(&mut self, ladder: Gb10GreenCtxLadder) -> bool {
        if ladder != self.current {
            self.current = ladder;
            self.transitions += 1;
            true
        } else {
            false
        }
    }

    pub fn gate(&self) -> BwContentionGate {
        self.current.gate()
    }

    pub fn snapshot(&self) -> GreenSnapshot {
        let (compute_sms, decode_sms) = self.current.sm_split();
        let gate = self.current.gate();
        GreenSnapshot {
            enabled: self.enabled,
            ladder: self.current.label().to_string(),
            compute_sms,
            decode_sms,
            streaming_window_bytes: if gate.enabled {
                STREAMING_WINDOW_BYTES
            } else {
                0
            },
            gate_enabled: gate.enabled,
            transitions: self.transitions,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use inkling2_core::LONG_CTX_FALLBACK_GLOBAL_KV_BYTES;

    #[test]
    fn disabled_scheduler_always_full_gpu() {
        let mut s = GreenCtxScheduler::new(false);
        assert_eq!(
            s.decide(100_000, 0, true, true),
            Gb10GreenCtxLadder::FULL_GPU
        );
        let snap = s.snapshot();
        assert!(!snap.enabled);
        assert_eq!((snap.compute_sms, snap.decode_sms), (48, 0));
        assert_eq!(snap.streaming_window_bytes, 0);
        assert!(!snap.gate_enabled);
    }

    #[test]
    fn enabled_scheduler_walks_the_ladder() {
        let mut s = GreenCtxScheduler::new(true);
        assert_eq!(
            s.decide(8192, 0, false, false),
            Gb10GreenCtxLadder::FULL_GPU
        );
        assert_eq!(
            s.decide(512, 0, false, true),
            Gb10GreenCtxLadder::RaggedInline
        );
        assert_eq!(
            s.decide(513, 0, false, true),
            Gb10GreenCtxLadder::LIGHT_MIXED
        );
        assert_eq!(
            s.decide(2048, 0, false, true),
            Gb10GreenCtxLadder::LIGHT_MIXED
        );
        assert_eq!(
            s.decide(8192, 0, false, true),
            Gb10GreenCtxLadder::HEAVY_MIXED
        );
        assert_eq!(s.decide(16, 0, true, true), Gb10GreenCtxLadder::HEAVY_MIXED);
        assert_eq!(
            s.decide(2048, LONG_CTX_FALLBACK_GLOBAL_KV_BYTES + 1, false, true),
            Gb10GreenCtxLadder::LONG_CTX_FALLBACK
        );
        assert_eq!(s.decide(0, 0, false, false), Gb10GreenCtxLadder::FULL_GPU);

        let snap = s.snapshot();
        assert_eq!(snap.ladder, "full_gpu");
        assert_eq!(snap.transitions, 5);
    }

    #[test]
    fn mixed_rungs_carry_the_16_mib_streaming_gate() {
        let mut s = GreenCtxScheduler::new(true);
        s.decide(8192, 0, false, true);
        let gate = s.gate();
        assert!(gate.enabled);
        assert_eq!(gate.streaming_window_bytes, 16 * 1024 * 1024);
        assert!(gate.access_property_streaming);
        let snap = s.snapshot();
        assert_eq!((snap.compute_sms, snap.decode_sms), (40, 8));
        assert_eq!(snap.streaming_window_bytes, STREAMING_WINDOW_BYTES);
        assert!(snap.gate_enabled);
    }

    #[test]
    fn observe_counts_only_real_transitions() {
        let mut s = GreenCtxScheduler::new(true);
        assert!(!s.observe(Gb10GreenCtxLadder::FULL_GPU));
        assert!(s.observe(Gb10GreenCtxLadder::LIGHT_MIXED));
        assert!(!s.observe(Gb10GreenCtxLadder::LIGHT_MIXED));
        assert_eq!(s.snapshot().transitions, 1);
        assert_eq!(AVAILABLE_GREEN_PAIRS, ["32/16", "40/8"]);
    }
}
