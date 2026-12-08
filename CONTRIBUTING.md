# Contributing to Perence

PRs, issues and discussions are all welcome. Thanks for being here.

We run a business too, so reviews on PRs and issues may be slow. Security issues are the exception: please report those privately through [GitHub security advisories](https://github.com/PcificLtd/perence/security/advisories/new) rather than a public issue.

## Optional: tell us how you worked it out

This part is **completely optional**.

When you submit a PR, if you're up for it, write up how you actually worked it out, as technical as you like. For example, if you found an L2 caching trick, explain how you found it, what you measured, and what didn't work.

It helps you, because explaining it sharpens it. And it helps us and everyone reading get better at this stuff.

## Before you open a PR

- Run `cargo test --workspace` and `cargo clippy --workspace --all-targets -- -D warnings`.
- Keep exact output.
- For performance changes, include before/after numbers and the hardware you ran on.
