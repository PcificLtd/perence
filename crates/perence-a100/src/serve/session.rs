use std::time::Instant;

use anyhow::{Context, Result, ensure};
use qwen4_core::VOCAB_SIZE;
use qwen4_server::{
    gpu_engine::{ThinkingBudgetTracker, single_stream_think_override},
    json_grammar::{GrammarVocab, mask_is_allowed},
    qwen4_sampler::{TokenSampler, penalties_active},
    qwen4_tokenizer::{ENDOFTEXT_ID, IM_END_ID, Qwen4Tokenizer, qwen4_shortlist_domain},
};

use crate::{
    cache::{PAGE, Row},
    device::{Device, Output},
    http::{Action, Event, Job},
    policy::{Proposal, decide, vision_positions},
};

pub(super) struct Session {
    pub job: Job,
    pub slot: usize,
    pub prompt: usize,
    pub cached: usize,
    pub cuts: Vec<usize>,
    pub expiry: Option<Instant>,
    pub due: usize,
    pub shortlist: bool,
    pub rng: TokenSampler,
    pub accepted: usize,
    pub lookahead: crate::policy::Lookahead,
    pub drafted: usize,
    checked: usize,
    pub done: bool,
    positions: Vec<(i32, i32, i32)>,
    thinking: Option<ThinkingBudgetTracker>,
}

impl Session {
    pub fn new(job: Job, slot: usize, tok: &Qwen4Tokenizer, list: &[i32]) -> Result<Self> {
        let prompt = job.tokens.len();
        let positions = if job.images.is_empty() {
            Vec::new()
        } else {
            let grids: Vec<_> = job.images.iter().map(|im| im.grid_thw).collect();
            vision_positions(&job.tokens, &grids)?
        };
        let thinking = job.thinking.and_then(|b| {
            ThinkingBudgetTracker::new(
                &job.tokens,
                tok.think_open_id(),
                tok.think_close_id(),
                Some(b.soft_tokens),
                Some(b.hard_tokens),
            )
        });
        let shortlist = !list.is_empty()
            && qwen4_shortlist_domain(&job.tokens)
            && tok.prompt_in_shortlist_ratio(&job.tokens, list) >= 0.75;
        let rng = TokenSampler::new(job.sampling.seed);
        let expiry = job.ttl.and_then(|ttl| Instant::now().checked_add(ttl));
        Ok(Self {
            slot,
            prompt,
            positions,
            thinking,
            shortlist,
            job,
            rng,
            expiry,
            cached: 0,
            cuts: Vec::new(),
            due: 0,
            accepted: 0,
            lookahead: Default::default(),
            drafted: 0,
            checked: 0,
            done: false,
        })
    }

    pub fn row(&self, pos: usize) -> Result<Row> {
        let mut row = Row::from_history(self.slot, &self.job.tokens, pos)?;
        if let Some(&(t, axes, img)) = self.positions.get(pos) {
            row.rope = t;
            row.axes = axes;
            row.vision = img;
        } else if let Some(&(t, _, _)) = self.positions.last() {
            row.rope += t + 1 - self.prompt as i32;
        }
        Ok(row)
    }

    pub fn feed(&self, end: usize) -> bool {
        end + 2048 > self.prompt || self.cuts.iter().any(|&c| c >= end && end + 2048 > c)
    }

    pub fn max_pages(&self) -> usize {
        (self.prompt + self.job.max_tokens.saturating_sub(1)).next_multiple_of(PAGE)
    }

    pub fn decoding(&self) -> bool {
        self.job.tokens.len() > self.prompt
    }

    pub fn left(&self) -> usize {
        self.job.max_tokens - (self.job.tokens.len() - self.prompt)
    }

    pub fn cancelled(&self) -> bool {
        self.job.response.is_closed()
    }

    pub fn greedy(&self) -> bool {
        self.job.sampling.temperature <= 1e-6 || self.job.sampling.top_k == 1
    }

    pub fn output(&self) -> Output {
        if self.job.action == Action::Prewarm {
            Output::None
        } else if penalties_active(&self.job.sampling, &[1]) {
            Output::Logits
        } else if self.greedy() && self.job.grammar.is_none() {
            Output::Greedy
        } else if self.greedy() || (1..=32).contains(&self.job.sampling.top_k) {
            Output::Ranked
        } else {
            Output::Logits
        }
    }

    pub fn rules(
        &self,
        dev: &mut Device,
        b: usize,
        steps: usize,
        vocab: &std::sync::Arc<GrammarVocab>,
    ) {
        let scale = if self.greedy() {
            1.0
        } else {
            1.0 / self.job.sampling.temperature
        };
        if let Some(g) = &self.job.grammar {
            dev.rules.schedule(
                scale,
                g,
                &dev.proposals.tokens[b * steps..(b + 1) * steps],
                vocab,
                [IM_END_ID, ENDOFTEXT_ID],
            );
        } else {
            dev.rules.unmasked(scale, steps + 1);
        }
    }

    pub fn finish(&mut self, reason: &str) {
        self.done = true;
        if self.drafted > 0 {
            let _ = self.job.response.send(Event::Stats {
                drafted: self.drafted,
                checked: self.checked,
                accepted: self.accepted,
            });
        }
        let _ = self.job.response.send(Event::Done {
            reason: reason.to_owned(),
            cached_tokens: self.cached,
        });
    }

    pub fn fail(&mut self, message: &str) {
        self.done = true;
        let _ = self.job.response.send(Event::Error(message.to_owned()));
    }

    fn select(
        &mut self,
        dev: &mut Device,
        out: Output,
        index: usize,
        draft: Option<usize>,
        vocab: &GrammarVocab,
    ) -> Result<(i32, bool)> {
        let proposed = draft.map(|d| dev.proposals.tokens[d]);
        if out == Output::Greedy {
            let id = dev.picks[index];
            return Ok((id, proposed == Some(id)));
        }
        let params = &self.job.sampling;
        let dist = if out == Output::Ranked {
            dev.ranked[index].distribution(&self.rng, params)?
        } else {
            let scores = &mut dev.logits[index * VOCAB_SIZE..(index + 1) * VOCAB_SIZE];
            if let Some(g) = &self.job.grammar {
                let mask = g.build_token_mask(vocab);
                for (i, x) in scores.iter_mut().enumerate() {
                    if !mask_is_allowed(&mask, i) {
                        *x = f32::NEG_INFINITY;
                    }
                }
            }
            ensure!(
                scores.iter().any(|x| x.is_finite()),
                "no valid token for the requested schema"
            );
            self.rng
                .build_distribution(scores, params, &self.job.tokens[self.prompt..])
        };
        if let Some(d) = draft
            && !self.greedy()
        {
            let p = &dev.proposals;
            let q = Proposal {
                token: p.tokens[d],
                ids: &p.ids[16 * d..16 * d + 16],
                probs: &p.probs[16 * d..16 * d + 16],
            };
            return decide(&dist, q, self.rng.next_f32(), self.rng.next_f32());
        }
        let id = if self.greedy() {
            dist.entries[0].0
        } else {
            dist.sample_with_u(self.rng.next_f32())
        };
        Ok((id, proposed == Some(id)))
    }

    pub fn produce(
        &mut self,
        dev: &mut Device,
        out: Output,
        index: usize,
        draft: Option<usize>,
        vocab: &GrammarVocab,
        tok: &Qwen4Tokenizer,
    ) -> Result<bool> {
        if self.cancelled() {
            return Ok(false);
        }
        let (id, accepted) = self.select(dev, out, index, draft, vocab)?;
        let (id, forced) = single_stream_think_override(
            &mut self.thinking,
            &self.job.tokens[self.prompt..],
            id,
            |t| tok.decode(&[t]),
        );
        let accepted = accepted && !forced;
        let eos = matches!(id, IM_END_ID | ENDOFTEXT_ID);
        if let Some(g) = &mut self.job.grammar {
            ensure!(
                g.advance_bytes(id, vocab.raw_piece(id), eos),
                "invalid grammar transition"
            );
        }
        self.checked += usize::from(draft.is_some());
        self.accepted += usize::from(accepted);
        debug_assert!(self.accepted <= self.checked && self.checked <= self.drafted);
        if eos {
            self.finish("stop");
            return Ok(false);
        }
        self.job.tokens.push(id);
        self.job
            .response
            .send(Event::Token(id))
            .ok()
            .context("cancelled")?;
        if self.left() == 0 {
            self.finish("length");
        }
        Ok(accepted && !self.done)
    }
}
