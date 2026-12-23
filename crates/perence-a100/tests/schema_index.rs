use qwen4_server::json_grammar::{GrammarVocab, JsonGrammarState, SchemaNode};
use serde_json::{Value, json};
use std::time::Instant;

fn compare(v: &GrammarVocab, schema: &Value, text: &str, ids: Vec<i32>) {
    let indexed = v.clone().index_prefixes();
    let mut a = JsonGrammarState::new(SchemaNode::from_json_schema(schema), false, None);
    let mut b = JsonGrammarState::new(SchemaNode::from_json_schema(schema), false, None);
    let mut reference = 0;
    let mut elapsed = 0;
    let mut worst = 0;
    for (i, id) in ids.iter().enumerate() {
        let start = Instant::now();
        let expected = a.build_token_mask(v);
        reference += start.elapsed().as_micros();
        let start = Instant::now();
        let mask = b.build_token_mask(&indexed);
        let dt = start.elapsed().as_micros();
        elapsed += dt;
        worst = worst.max(dt);
        assert!(mask == expected, "mask changed at {i} of {text}");
        let raw = v.raw_piece(*id);
        assert!(a.advance_bytes(*id, raw, false), "{i} {id} {text}");
        assert!(b.advance_bytes(*id, raw, false));
    }
    assert!(b.is_complete() && a.is_complete());
    assert!(a.build_token_mask(v) == b.build_token_mask(&indexed));
    eprintln!(
        "states={} serial_us={reference} indexed_us={elapsed} max_us={worst}",
        ids.len()
    );
}

fn examples() -> Vec<(Value, &'static str)> {
    vec![
        (
            json!({"type":"object","properties":{"route":{"type":"string"},"count":{"type":"integer","minimum":-200,"maximum":44},"fragile":{"type":"boolean"}},"additionalProperties":false,"required":["route","count","fragile"]}),
            r#"{"route":"Waterloo \"North\"","fragile":false,"count":-123}"#,
        ),
        (
            json!({"type":"array","items":{"anyOf":[{"type":"number"},{"type":"null"},{"type":"boolean"},{"type":"string","minLength":2}]}}),
            r#"[3.61e-1,null,true,"Q\uD83D\uDE04","up"]"#,
        ),
        (
            json!({"type":"object","properties":{"id":{"type":"string","enum":["ab","ac","ad"]},"items":{"type":"array","items":{"type":"integer"}}},"additionalProperties":false}),
            r#"{ "id" : "ac", "items":[21,7,13] }"#,
        ),
    ]
}

#[test]
fn indexed_traversal_matches_separate_transitions() {
    let mut pieces: Vec<_> = (0..128).map(|b| vec![b as u8]).collect();
    for &x in b"{ \\Fu01a\"%:},n" {
        for &y in b"{}0123456789+-,.:\"\\ ntrabexF]" {
            for &z in b"~\\\"09E}\n" {
                pieces.push(vec![x, y, z]);
            }
        }
    }
    pieces.extend([
        vec![b'1'],
        vec![],
        b"\\uD83D".to_vec(),
        b"true".to_vec(),
        b"abcd".to_vec(),
    ]);
    let v = GrammarVocab::build_raw(pieces, vec![0]);
    for (shape, text) in examples() {
        compare(&v, &shape, text, text.bytes().map(i32::from).collect());
    }
}

#[cfg(feature = "ampere")]
#[test]
fn all_qwen_vocabulary_masks_are_identical() {
    use qwen4_server::qwen4_tokenizer::Qwen4Tokenizer;
    let root = std::path::PathBuf::from(std::env::var("A100_CHECKPOINT").unwrap());
    let tok = Qwen4Tokenizer::from_dir(root.join("qwen")).unwrap();
    let v = GrammarVocab::from_tokenizer(&tok);
    for (shape, text) in examples() {
        compare(&v, &shape, text, tok.tokenize_segment(text, false));
    }
}
