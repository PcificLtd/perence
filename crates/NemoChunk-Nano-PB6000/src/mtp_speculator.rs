use crate::model_config::HIDDEN_SIZE;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MtpDraftShortlist {
    pub vocab_entries: usize,
    pub hidden_dim: usize,
}

impl MtpDraftShortlist {
    pub const fn pro6000_32k() -> Self {
        Self {
            vocab_entries: 32_768,
            hidden_dim: HIDDEN_SIZE,
        }
    }

    pub const fn nvfp4_bytes(self) -> usize {
        (self.vocab_entries * self.hidden_dim / 16) * 9
    }

    pub const fn fits_in_l2(self, l2_bytes: usize) -> bool {
        self.nvfp4_bytes() * 2 <= l2_bytes
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MtpVerifyOutcome {
    pub committed_tokens: Vec<u32>,
    pub accepted_draft_count: usize,
    pub rollback_tokens: usize,
}

pub fn verify_mtp_greedy_round(
    draft_tokens: &[u32],
    target_argmax_tokens: &[u32],
) -> MtpVerifyOutcome {
    debug_assert!(
        target_argmax_tokens.len() > draft_tokens.len(),
        "target verify must produce k+1 argmax tokens for k draft tokens"
    );

    let mut committed = Vec::with_capacity(draft_tokens.len() + 1);
    let mut accepted = 0usize;

    for (idx, &draft) in draft_tokens.iter().enumerate() {
        let target = target_argmax_tokens[idx];
        committed.push(target);
        if target == draft {
            accepted += 1;
        } else {
            return MtpVerifyOutcome {
                committed_tokens: committed,
                accepted_draft_count: accepted,
                rollback_tokens: draft_tokens.len() - accepted,
            };
        }
    }

    committed.push(target_argmax_tokens[draft_tokens.len()]);
    MtpVerifyOutcome {
        committed_tokens: committed,
        accepted_draft_count: accepted,
        rollback_tokens: 0,
    }
}

#[derive(Debug, Clone, Copy)]
struct WidthStats {
    ema_ms_per_tok: f64,
    ema_committed: f64,
    rounds: u64,
    consecutive_losses: u32,
    paused_until_round: u64,
}

impl Default for WidthStats {
    fn default() -> Self {
        Self {
            ema_ms_per_tok: 0.0,
            ema_committed: 1.0,
            rounds: 0,
            consecutive_losses: 0,
            paused_until_round: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct MtpAdaptiveController {
    max_depth: usize,
    max_spec_concurrency: usize,
    global_round: u64,
    ema_plain_ms_per_tok: f64,
    widths: Vec<WidthStats>,
}

impl MtpAdaptiveController {
    pub fn new(max_depth: usize) -> Self {
        let clamped = max_depth.min(5);
        Self {
            max_depth: clamped,
            max_spec_concurrency: 8,
            global_round: 0,
            ema_plain_ms_per_tok: 3.1,
            widths: vec![WidthStats::default(); clamped + 1],
        }
    }

    pub fn record_round(
        &mut self,
        width: usize,
        completed_round_ms: f64,
        committed_tokens: usize,
        plain_baseline_ms_per_tok: f64,
    ) {
        self.record_round_fractional(
            width,
            completed_round_ms,
            committed_tokens.max(1) as f64,
            plain_baseline_ms_per_tok,
        );
    }

    pub fn record_round_fractional(
        &mut self,
        width: usize,
        completed_round_ms: f64,
        committed_tokens: f64,
        plain_baseline_ms_per_tok: f64,
    ) {
        self.global_round += 1;
        let alpha = 0.25;
        self.ema_plain_ms_per_tok =
            (1.0 - alpha) * self.ema_plain_ms_per_tok + alpha * plain_baseline_ms_per_tok.max(0.1);

        let w = width.min(self.max_depth);
        if w == 0 {
            return;
        }
        let committed = committed_tokens.max(1.0);
        let ms_per_tok = completed_round_ms.max(0.05) / committed;

        let stats = &mut self.widths[w];
        if stats.rounds == 0 {
            stats.ema_ms_per_tok = ms_per_tok;
            stats.ema_committed = committed;
        } else {
            stats.ema_ms_per_tok = (1.0 - alpha) * stats.ema_ms_per_tok + alpha * ms_per_tok;
            stats.ema_committed = (1.0 - alpha) * stats.ema_committed + alpha * committed;
        }
        stats.rounds += 1;

        if stats.ema_ms_per_tok > self.ema_plain_ms_per_tok * 1.03 {
            stats.consecutive_losses += 1;
            if stats.consecutive_losses >= 4 {
                stats.paused_until_round = self.global_round + 24;
                stats.consecutive_losses = 0;
            }
        } else {
            stats.consecutive_losses = 0;
        }
    }

    pub fn recommended_width(&self, live_batch: usize) -> usize {
        if self.max_depth == 0 || live_batch == 0 || live_batch > self.max_spec_concurrency {
            return 0;
        }

        let cap = if live_batch <= 4 {
            self.max_depth
        } else {
            self.max_depth.min(2)
        };

        let mut best_w = 0usize;
        let mut best_ms_per_tok = self.ema_plain_ms_per_tok;

        for w in (1..=cap).rev() {
            let s = self.widths[w];
            if self.global_round < s.paused_until_round {
                continue;
            }

            if s.rounds < 3 {
                if best_w == 0 {
                    return w;
                }
                continue;
            }
            if s.ema_ms_per_tok < best_ms_per_tok {
                best_ms_per_tok = s.ema_ms_per_tok;
                best_w = w;
            }
        }
        best_w
    }

    pub fn mean_committed_for_width(&self, width: usize) -> f64 {
        self.widths
            .get(width)
            .map(|s| s.ema_committed)
            .unwrap_or(1.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MtpTreeNode {
    pub parent: Option<usize>,
    pub token_id: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MtpTreeVerifyOutcome {
    pub committed_tokens: Vec<u32>,
    pub accepted_draft_count: usize,
    pub committed_node_path: Vec<usize>,
}

pub fn verify_mtp_tree_greedy_round(
    tree: &[MtpTreeNode],
    target_next_for_node: &[u32],
) -> MtpTreeVerifyOutcome {
    assert!(!tree.is_empty());
    assert_eq!(tree.len(), target_next_for_node.len());

    let mut committed_tokens = Vec::new();
    let mut committed_node_path = vec![0usize];
    let mut accepted_draft_count = 0usize;
    let mut cur = 0usize;

    loop {
        let target_tok = target_next_for_node[cur];
        committed_tokens.push(target_tok);

        let next_child = tree
            .iter()
            .enumerate()
            .skip(cur + 1)
            .find(|(_, node)| node.parent == Some(cur) && node.token_id == target_tok)
            .map(|(idx, _)| idx);

        match next_child {
            Some(child_idx) => {
                accepted_draft_count += 1;
                committed_node_path.push(child_idx);
                cur = child_idx;
            }
            None => break,
        }
    }

    MtpTreeVerifyOutcome {
        committed_tokens,
        accepted_draft_count,
        committed_node_path,
    }
}
