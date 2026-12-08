// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Pcific Marketplaces Ltd

use anyhow::Result;

#[tokio::main]
async fn main() -> Result<()> {
    pcific_bench::config::run_cli().await
}
