use anyhow::Result;
use bench_infra::report::scan_text_for_hygiene;
use regex::Regex;
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// SHA-256 digests of lowercase banned single tokens (zero plaintext banned strings in repo).
const ALWAYS_BANNED_TOKEN_SHA256: [&str; 6] = [
    "9e66a118b9a0fb8cada5eb0f357806a21cc067fa4b9d9f76eb9773a24e022438",
    "7f871cbf905f6e0cd598b11609f33f609e60a61892ac6b37e80cf1de282ee367",
    "8369762ae90ec0b2252931df46d51aa11a4c0727669c41c7157e6da8a88430f3",
    "aa0e09c406dd0db1a3bb250216045e81644d26c961c0e8c34e8a0354476ca6d4",
    "dc2c8e42b6e7673d688f692e4d69f108a522e28d2b7bfc88e0d46419a4064500",
    "8988a2f8bbc135b4ef033d344a514cc6d20de5305795d213552fc4fe5cb632ac",
];

/// SHA-256 digest of org token banned in all source, fixture, test, and documentation files.
const ORG_TOKEN_SHA256: &str =
    "b180d2d09bd475fe2a0f8f0c5a756b6fecb2173ae3baf263b6331c1d7622e753";

/// SHA-256 digests of banned two-word phrases normalized with single space or hyphen.
const BANNED_PHRASE_SHA256: [&str; 2] = [
    "b1c22f3861c4f41a8bd7e7f6288dcf69684f8519c218c4394d17070f654f2c28",
    "2ac8e2e7d930b1cc8c1dc8aaf50b5b9947a8166307bb80f9f107ebd8a4fd0f79",
];

/// SHA-256 digest of engine/product crate prefix forbidden from imports or dependencies.
const PRODUCT_CRATE_PREFIX_SHA256: &str =
    "9ef694485338117e263a0e1f97c5ed1ec3fbfaedb76de7a235492a03507354a8";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuardViolation {
    pub path: String,
    pub rule: String,
    pub detail: String,
}

fn token_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[A-Za-z0-9_]+").unwrap())
}

fn path_dep_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r#"path\s*=\s*"([^"]+)""#).unwrap())
}

fn sha256_hex(s: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(s.as_bytes());
    hex::encode(hasher.finalize())
}

pub fn scan_text(label: &str, content: &str, is_cargo_toml: bool) -> Vec<GuardViolation> {
    let mut violations = Vec::new();

    for h in scan_text_for_hygiene(label, content) {
        violations.push(GuardViolation {
            path: h.path,
            rule: h.rule,
            detail: h.detail,
        });
    }

    let tokens: Vec<String> = token_re()
        .find_iter(content)
        .map(|m| m.as_str().to_ascii_lowercase())
        .collect();

    for tok in &tokens {
        let digest = sha256_hex(tok);
        if ALWAYS_BANNED_TOKEN_SHA256.contains(&digest.as_str()) {
            violations.push(GuardViolation {
                path: label.to_string(),
                rule: "BANNED_TERM".to_string(),
                detail: format!("Matched banned token digest {digest}"),
            });
        }
        if !is_cargo_toml && digest == ORG_TOKEN_SHA256 {
            violations.push(GuardViolation {
                path: label.to_string(),
                rule: "BANNED_ORG_TERM".to_string(),
                detail: format!("Matched restricted org token digest {digest}"),
            });
        }

        // Check leading underscore segment for product crate imports (e.g. `<prefix>_core`).
        let first_seg = tok.split('_').next().unwrap_or(tok);
        if sha256_hex(first_seg) == PRODUCT_CRATE_PREFIX_SHA256 {
            violations.push(GuardViolation {
                path: label.to_string(),
                rule: "PRODUCT_CRATE_IMPORT".to_string(),
                detail: "Found forbidden product crate reference".to_string(),
            });
        }
    }

    for pair in tokens.windows(2) {
        let space_joined = format!("{} {}", pair[0], pair[1]);
        let hyphen_joined = format!("{}-{}", pair[0], pair[1]);
        for candidate in [&space_joined, &hyphen_joined] {
            let digest = sha256_hex(candidate);
            if BANNED_PHRASE_SHA256.contains(&digest.as_str()) {
                violations.push(GuardViolation {
                    path: label.to_string(),
                    rule: "BANNED_PHRASE".to_string(),
                    detail: format!("Matched banned phrase digest {digest}"),
                });
            }
        }
    }

    if is_cargo_toml {
        for cap in path_dep_re().captures_iter(content) {
            let dep_path = &cap[1];
            if dep_path != ".." {
                violations.push(GuardViolation {
                    path: label.to_string(),
                    rule: "DISALLOWED_PATH_DEP".to_string(),
                    detail: format!("Disallowed path dependency '{dep_path}' in Cargo.toml"),
                });
            }
        }
        // Only the single bench_infra parent harness dependency may reference the parent package.
        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with('#') {
                continue;
            }
            let has_org_tok = token_re()
                .find_iter(trimmed)
                .any(|m| sha256_hex(&m.as_str().to_ascii_lowercase()) == ORG_TOKEN_SHA256);
            if has_org_tok && !trimmed.starts_with("bench_infra =") {
                violations.push(GuardViolation {
                    path: label.to_string(),
                    rule: "BANNED_ORG_TERM".to_string(),
                    detail: "Unexpected restricted org reference in Cargo.toml".to_string(),
                });
            }
        }
    }

    violations
}

fn collect_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    if !dir.exists() {
        return Ok(());
    }
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if path.is_dir() {
            if matches!(name_str.as_ref(), "target" | ".git" | "node_modules") {
                continue;
            }
            collect_files(&path, out)?;
        } else if path.is_file() {
            if name_str == "Cargo.lock" {
                continue;
            }
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
            if matches!(
                ext,
                "rs" | "md" | "json" | "jsonl" | "toml" | "html" | "svg" | "txt" | "csv"
            ) || name_str == "LICENSE"
            {
                out.push(path);
            }
        }
    }
    Ok(())
}

pub fn audit_benchmark_tree(root: &Path) -> Result<Vec<GuardViolation>> {
    let mut files = Vec::new();
    collect_files(root, &mut files)?;
    files.sort();
    let mut violations = Vec::new();
    for path in files {
        let content = fs::read_to_string(&path)?;
        let label = path.display().to_string();
        let is_cargo_toml = path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n == "Cargo.toml");
        violations.extend(scan_text(&label, &content, is_cargo_toml));
    }
    Ok(violations)
}
