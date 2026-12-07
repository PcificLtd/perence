use crate::fixtures::{AskCase, StudioCase};
use rand_chacha::ChaCha8Rng;
use rand_core::{RngCore, SeedableRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TypingStep {
    TypeText { text: String, delay_ms: u64 },
    Pause { duration_ms: u64 },
    Backspace { count: usize, delay_ms: u64 },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SellerReply {
    pub think_delay_ms: u64,
    pub reply_text: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AskFollowup {
    pub think_delay_ms: u64,
    pub message: String,
    pub photos: Vec<String>,
}

fn seeded_rng(seed: u64, domain: &str, session_id: &str, turn_index: usize) -> ChaCha8Rng {
    let mut h = Sha256::new();
    h.update(b"threadline-persona-v1:");
    h.update(seed.to_le_bytes());
    h.update(domain.as_bytes());
    h.update(session_id.as_bytes());
    h.update((turn_index as u64).to_le_bytes());
    let digest: [u8; 32] = h.finalize().into();
    ChaCha8Rng::from_seed(digest)
}

fn rng_range(rng: &mut ChaCha8Rng, lo: u64, hi_inclusive: u64) -> u64 {
    let span = hi_inclusive.saturating_sub(lo).saturating_add(1);
    lo + (rng.next_u64() % span)
}

fn adjacent_typo_char(ch: char) -> char {
    match ch.to_ascii_lowercase() {
        'a' => 's',
        'e' => 'r',
        'i' => 'o',
        'o' => 'p',
        's' => 'd',
        't' => 'y',
        'n' => 'm',
        'c' => 'v',
        _ => 'x',
    }
}

pub fn generate_typing_plan(
    seed: u64,
    session_id: &str,
    turn_index: usize,
    target_text: &str,
) -> Vec<TypingStep> {
    let mut rng = seeded_rng(seed, "typing", session_id, turn_index);
    let chars: Vec<char> = target_text.chars().collect();
    let mut steps = Vec::new();
    let mut idx = 0usize;
    let mut words_since_pause = 0usize;
    let mut did_typo = false;

    while idx < chars.len() {
        let remaining = chars.len() - idx;
        let chunk_len = (rng_range(&mut rng, 1, 4) as usize).min(remaining);
        let chunk: String = chars[idx..idx + chunk_len].iter().collect();

        // Inject an occasional realistic typo followed by backspace and correction.
        if !did_typo
            && idx > 4
            && remaining >= 4
            && chars[idx].is_ascii_alphabetic()
            && rng.next_u64().is_multiple_of(5)
        {
            let wrong = adjacent_typo_char(chars[idx]);
            steps.push(TypingStep::TypeText {
                text: wrong.to_string(),
                delay_ms: rng_range(&mut rng, 65, 130),
            });
            steps.push(TypingStep::Pause {
                duration_ms: rng_range(&mut rng, 140, 280),
            });
            steps.push(TypingStep::Backspace {
                count: 1,
                delay_ms: rng_range(&mut rng, 60, 110),
            });
            did_typo = true;
        }

        let per_char_ms = rng_range(&mut rng, 45, 95);
        steps.push(TypingStep::TypeText {
            text: chunk.clone(),
            delay_ms: per_char_ms * (chunk_len as u64),
        });

        let space_count = chunk.chars().filter(|c| *c == ' ').count();
        words_since_pause += space_count;
        let has_punct = chunk.chars().any(|c| matches!(c, ',' | '.' | '?' | '!'));

        if (has_punct || words_since_pause >= 4) && idx + chunk_len < chars.len() {
            steps.push(TypingStep::Pause {
                duration_ms: rng_range(&mut rng, 220, 680),
            });
            words_since_pause = 0;
        }

        idx += chunk_len;
    }

    // Ensure at least one brief natural pause before hitting send on multi-word text.
    if !steps.iter().any(|s| matches!(s, TypingStep::Pause { .. })) && chars.len() >= 8 {
        steps.push(TypingStep::Pause {
            duration_ms: rng_range(&mut rng, 200, 450),
        });
    }

    steps
}

pub fn apply_typing_plan(steps: &[TypingStep]) -> String {
    let mut buf = String::new();
    for step in steps {
        match step {
            TypingStep::TypeText { text, .. } => buf.push_str(text),
            TypingStep::Pause { .. } => {}
            TypingStep::Backspace { count, .. } => {
                for _ in 0..*count {
                    buf.pop();
                }
            }
        }
    }
    buf
}

pub fn build_seller_reply(
    seed: u64,
    session_id: &str,
    case: &StudioCase,
    assistant_text: &str,
) -> Option<SellerReply> {
    let lower = assistant_text.to_ascii_lowercase();
    let asks_question = assistant_text.contains('?')
        || lower.contains("what size")
        || lower.contains("could you share")
        || lower.contains("could you confirm")
        || lower.contains("please share")
        || lower.contains("let me know")
        || case
            .expected_question_keywords
            .iter()
            .any(|kw| lower.contains(&kw.to_ascii_lowercase()) && lower.contains("missing"));

    if !asks_question {
        return None;
    }

    let mut rng = seeded_rng(seed, "seller_reply", session_id, 1);
    let think_delay_ms = rng_range(&mut rng, 1200, 3400);

    // Match the most relevant seller answer key mentioned in the assistant's question.
    for (key, answer) in &case.seller_answers {
        if lower.contains(&key.to_ascii_lowercase()) {
            return Some(SellerReply {
                think_delay_ms,
                reply_text: answer.clone(),
            });
        }
    }

    if let Some((_, first_answer)) = case.seller_answers.iter().next() {
        return Some(SellerReply {
            think_delay_ms,
            reply_text: first_answer.clone(),
        });
    }

    // Fallback: synthesize confirmation from case expected fields.
    let summary_parts: Vec<String> = case
        .expected_listing_fields
        .iter()
        .map(|(k, v)| format!("{k}: {v}"))
        .collect();
    Some(SellerReply {
        think_delay_ms,
        reply_text: format!("Sure, here are the details: {}. Please go ahead and submit it.", summary_parts.join(", ")),
    })
}

pub fn build_ask_followup(seed: u64, session_id: &str, case: &AskCase) -> AskFollowup {
    let mut rng = seeded_rng(seed, "ask_followup", session_id, 1);
    let think_delay_ms = rng_range(&mut rng, 1400, 3800);
    AskFollowup {
        think_delay_ms,
        message: case.followup_message.clone(),
        photos: case.followup_photos.clone(),
    }
}
