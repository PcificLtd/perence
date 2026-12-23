use perence_a100::rules::Rules;
use qwen4_server::json_grammar::{GrammarVocab, JsonGrammarState, SchemaNode};
use serde_json::json;
use std::sync::Arc;

#[test]
fn deferred_masks_match_live_state_across_slots_and_prune_invalid_suffixes() {
    let words = [
        "{",
        "\"amount\"",
        ":",
        "12",
        "}",
        "[",
        "true",
        "$",
        "\"name\"",
        "\"Ada\"",
    ];
    let vocab = Arc::new(GrammarVocab::build(
        words.iter().map(|s| s.to_string()).collect(),
        vec![7],
    ));
    let shape = |s: &str, t: &str| {
        JsonGrammarState::new(
            SchemaNode::from_json_schema(&json!({
                "type":"object","properties":{(s):{"type":t}},"required":[s],"additionalProperties":false
            })),
            false,
            None,
        )
    };
    let mut rules = Rules::default();
    rules.unmasked(0.5, 2);
    let mut expected = vec![];
    for (key, kind, path) in [
        ("amount", "integer", [0, 1, 2, 3, 4]),
        ("name", "string", [0, 8, 2, 9, 4]),
    ] {
        let mut state = shape(key, kind);
        rules.schedule(2., &state, &path, &vocab, [7, 7]);
        expected.push(state.build_token_mask(&vocab));
        for id in path {
            assert!(state.advance_bytes(id, vocab.raw_piece(id), false));
            expected.push(state.build_token_mask(&vocab));
        }
    }
    rules.schedule(1., &shape("name", "string"), &[5, 6], &vocab, [7, 7]);
    assert_eq!(rules.pending_rows(), 15);
    assert!(rules.words().is_empty());
    rules.resolve(vocab.mask_words).unwrap();
    assert_eq!(rules.pending_rows(), 0);
    for rule in &rules.filters()[..2] {
        assert_eq!(rule.scale, 0.5);
        assert_eq!(rule.offset, -1);
    }
    for (r, m) in rules.filters()[2..14].iter().zip(&expected) {
        assert_eq!(r.scale, 2.);
        let first = r.offset as usize;
        assert_eq!(&rules.words()[first..first + vocab.mask_words], m.as_ref());
    }
    for r in &rules.filters()[15..] {
        assert_eq!(rules.words()[r.offset as usize], vocab.eos_only_mask[0]);
    }
    rules.clear();
    assert!(rules.filters().is_empty() && rules.words().is_empty());
    rules.schedule(1., &shape("name", "string"), &[], &vocab, [7, 7]);
    assert!(rules.resolve(vocab.mask_words + 1).is_err());
}
