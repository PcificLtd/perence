use clap::Parser;
use pcific_bench::config::{CategoryId, Cli};
use pcific_bench::workloads::{
    generate_corpus_manifest, generate_h1_prefix_item, generate_item, generate_n128k_item,
    set_prose,
};
use sha2::{Digest, Sha256};

#[test]
fn opted_in_prose_preserves_the_task_and_manifest_identity() {
    let cli =
        Cli::try_parse_from(["pcific-bench", "gen-manifest", "--prose-file", "book.txt"]).unwrap();
    assert_eq!(cli.prose_file.unwrap().to_str(), Some("book.txt"));
    let original = generate_corpus_manifest(20270419, 1).unwrap();
    assert!(original.prose_sha256.is_none());
    let fixed = generate_item(31, "H4", CategoryId::Cat05StrictJson, 30, Some(1024), true).unwrap();
    assert!(set_prose("too short".to_string()).is_err());
    assert!(set_prose("9".repeat(560000)).is_err());
    let corpus = (0..10000)
        .map(|i| {
            let mut value =
                String::from("The factory team scheduled a production review for site ");
            for offset in 0..4 {
                value.push(char::from(b'a' + ((i / 26usize.pow(offset)) % 26) as u8));
            }
            value.push_str(".\n");
            value
        })
        .collect::<String>();
    let fingerprint = hex::encode(Sha256::digest(corpus.as_bytes()));
    set_prose(corpus).unwrap();
    assert!(generate_h1_prefix_item(31, 240_000, 0, false).is_err());
    assert!(
        generate_item(
            31,
            "H4",
            CategoryId::Cat01BusinessChat,
            1,
            Some(230_000),
            true
        )
        .is_err()
    );
    let changed = generate_corpus_manifest(20270419, 1).unwrap();
    assert_ne!(original.manifest_sha256, changed.manifest_sha256);
    assert_eq!(changed.prose_sha256, Some(fingerprint));
    let adapted =
        generate_item(31, "H4", CategoryId::Cat05StrictJson, 30, Some(1024), true).unwrap();
    assert_eq!(fixed.json_schema, adapted.json_schema);
    assert_eq!(fixed.system_prompt, adapted.system_prompt);
    assert_eq!(fixed.user_prompt.len(), adapted.user_prompt.len());
    assert!(adapted.user_prompt.contains("production review"));
    assert!(adapted.user_prompt.contains("SKU-AX-"));
    let first = generate_h1_prefix_item(31, 8192, 0, false).unwrap();
    let other = generate_h1_prefix_item(31, 8192, 12, false).unwrap();
    assert_eq!(first.system_prompt, other.system_prompt);
    assert_ne!(first.user_prompt, other.user_prompt);
    for depth in [20, 50, 80] {
        let item = generate_n128k_item(31, 99, 262144, depth).unwrap();
        assert!(item.user_prompt.matches("production review").count() > 6000);
        assert_eq!(
            item.user_prompt
                .matches("AUTHORITATIVE FINAL AUDIT VALUE")
                .count(),
            1
        );
        let location = item
            .user_prompt
            .find("AUTHORITATIVE FINAL AUDIT VALUE")
            .unwrap();
        assert!(
            (location as f64 / item.user_prompt.len() as f64 - depth as f64 / 100.).abs() < 0.01
        );
        let again = generate_n128k_item(31, 99, 262144, depth).unwrap();
        assert_eq!(item.user_prompt, again.user_prompt);
    }
}

#[test]
fn sectors_take_a_separate_repository_excerpt() {
    let cli = Cli::try_parse_from([
        "pcific-bench",
        "sectors",
        "--gpu",
        "v6e",
        "--coding-file",
        "sample.rs",
    ])
    .unwrap();
    let pcific_bench::config::Command::Sectors(args) = cli.command else {
        panic!("expected sector arguments");
    };
    assert_eq!(args.coding_file.unwrap().to_str(), Some("sample.rs"));
}
