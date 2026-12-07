use pcific_bench::config::{CategoryId, PUBLIC_SEED};
use pcific_bench::report::{audit_directory, scan_text_for_hygiene};
use pcific_bench::workloads::generate_item;
use std::path::Path;

#[test]
fn hygiene_audit_source_and_docs_are_clean() {
    let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let findings = audit_directory(crate_root).expect("audit_directory should succeed");
    assert!(
        findings.is_empty(),
        "Expected zero hygiene findings in crate tree, found: {findings:#?}"
    );
}

#[test]
fn hygiene_audit_generated_corpus_is_clean() {
    for &seed in &[PUBLIC_SEED, 998877665544332211u64] {
        for &cat in CategoryId::all_business_mix() {
            for idx in 0..2u64 {
                let item = generate_item(seed, "hygiene-test", cat, idx, Some(256), true)
                    .expect("generate_item should succeed");
                let label = format!("{}-{}-{}", seed, cat.as_str(), idx);
                let sys_findings = scan_text_for_hygiene(&label, &item.system_prompt);
                let user_findings = scan_text_for_hygiene(&label, &item.user_prompt);
                assert!(
                    sys_findings.is_empty(),
                    "System prompt hygiene failure for {label}: {sys_findings:#?}"
                );
                assert!(
                    user_findings.is_empty(),
                    "User prompt hygiene failure for {label}: {user_findings:#?}"
                );
            }
        }
    }
}

#[test]
fn hygiene_scanner_catches_non_loopback_ips_dashes_and_secrets_while_allowing_loopback() {
    let clean = "Connect to http://127.0.0.1:8000 or http://0.0.0.0:9000 or [::1]:8080 - safe.";
    assert!(scan_text_for_hygiene("clean", clean).is_empty());

    let bad_ip = format!("Private host {}.{}.{}.{} leaked", 192, 168, 10, 42);
    assert!(
        !scan_text_for_hygiene("bad_ip", &bad_ip).is_empty(),
        "Non-loopback IPv4 must be flagged"
    );

    let bad_dash = format!("Avoid {} dashes", '\u{2014}');
    assert!(
        !scan_text_for_hygiene("bad_dash", &bad_dash).is_empty(),
        "Em dash must be flagged"
    );

    let bad_en_dash = format!("Range 1{}5", '\u{2013}');
    assert!(
        !scan_text_for_hygiene("bad_en_dash", &bad_en_dash).is_empty(),
        "En dash must be flagged"
    );

    let bad_key = format!(
        "Authorization: Bearer {}-{}-{}",
        "sk", "live", "1234567890abcdef1234567890"
    );
    assert!(
        !scan_text_for_hygiene("bad_key", &bad_key).is_empty(),
        "Secret key pattern must be flagged"
    );
}
