use scenario_bench::guard::{audit_benchmark_tree, scan_text};
use std::path::Path;

#[test]
fn benchmark_tree_has_zero_banned_terms_or_product_imports() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let violations = audit_benchmark_tree(root).expect("audit_benchmark_tree should succeed");
    assert!(
        violations.is_empty(),
        "Expected zero banned-term or product-import violations, found: {violations:#?}"
    );
}

#[test]
fn guard_catches_banned_terms_product_imports_and_dashes() {
    // Construct test strings dynamically so zero forbidden literals live in the repo.
    let bad_vendor_a = format!("{}{}", "je", "v");
    assert!(
        !scan_text("t1", &format!("talk to {bad_vendor_a} api"), false).is_empty(),
        "must flag banned token"
    );

    let bad_vendor_b = format!("{}{}", "open", "router");
    assert!(
        !scan_text("t2", &format!("via {bad_vendor_b}"), false).is_empty(),
        "must flag banned router name"
    );

    let bad_engine = format!("{}{}", "bas", "alt");
    assert!(
        !scan_text("t3", &format!("compare against {bad_engine}"), false).is_empty(),
        "must flag banned engine name"
    );

    let bad_build = format!("{}{}", "ba", "zel");
    assert!(
        !scan_text("t4", &format!("built with {bad_build}"), false).is_empty(),
        "must flag banned build-tool homonym"
    );

    let bad_phrase = format!("{}{} {}{}", "Dis", "pute", "Pa", "ck");
    assert!(
        !scan_text("t5", &format!("generate {bad_phrase} bundle"), false).is_empty(),
        "must flag banned product phrase"
    );

    let bad_org = format!("{}{}", "pci", "fic");
    assert!(
        !scan_text("README.md", &format!("built for {bad_org} customers"), false).is_empty(),
        "must flag org name in README and source files"
    );

    let prod_prefix = format!("{}{}", "qw", "en4");
    let bad_crate = format!("use {prod_prefix}_{}::Config;", "core");
    assert!(
        !scan_text("src/foo.rs", &bad_crate, false).is_empty(),
        "must flag product crate import in rust source"
    );

    let bad_cargo_dep = format!("{prod_prefix}-server = {{ path = \"../../../crates/server\" }}");
    assert!(
        !scan_text("Cargo.toml", &bad_cargo_dep, true).is_empty(),
        "must flag product crate dependency in Cargo.toml"
    );

    let bad_dash = format!("Avoid {} em dash", '\u{2014}');
    assert!(
        !scan_text("README.md", &bad_dash, false).is_empty(),
        "must flag em dash"
    );

    let clean = "Threadline marketplace Studio, Guard, and Ask benchmark on http://127.0.0.1:8000.";
    assert!(
        scan_text("README.md", clean, false).is_empty(),
        "clean open-source text must pass"
    );
}
