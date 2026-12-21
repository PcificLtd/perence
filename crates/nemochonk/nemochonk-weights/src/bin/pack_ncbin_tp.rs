use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use nemochonk_weights::tp_shard::{
    DEFAULT_LM_HEAD_STRIPE_ROWS, TpShardOptions, parse_tp_replicate_groups,
    shard_ncbin_to_tp2_with_options,
};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut src: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut replicate_groups: Vec<String> = Vec::new();
    let mut shard_lm_head = false;
    let mut lm_head_stripe_rows: Option<usize> = None;
    let mut shard_latent_up = false;
    let mut pretranspose_w2 = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--src" => {
                src = Some(PathBuf::from(
                    args.next().context("missing value for --src")?,
                ));
            }
            "--out-dir" => {
                out_dir = Some(PathBuf::from(
                    args.next().context("missing value for --out-dir")?,
                ));
            }
            "--replicate-groups" => {
                let raw = args
                    .next()
                    .context("missing value for --replicate-groups")?;
                replicate_groups =
                    parse_tp_replicate_groups(&raw).map_err(|e| anyhow::anyhow!(e.to_string()))?;
            }
            other if other.starts_with("--replicate-groups=") => {
                let raw = &other["--replicate-groups=".len()..];
                replicate_groups =
                    parse_tp_replicate_groups(raw).map_err(|e| anyhow::anyhow!(e.to_string()))?;
            }
            "--shard-lm-head" => shard_lm_head = true,
            "--lm-head-stripe-rows" => {
                let raw = args
                    .next()
                    .context("missing value for --lm-head-stripe-rows")?;
                lm_head_stripe_rows = Some(
                    raw.parse::<usize>()
                        .with_context(|| format!("invalid --lm-head-stripe-rows '{raw}'"))?,
                );
            }
            other if other.starts_with("--lm-head-stripe-rows=") => {
                let raw = &other["--lm-head-stripe-rows=".len()..];
                lm_head_stripe_rows = Some(
                    raw.parse::<usize>()
                        .with_context(|| format!("invalid --lm-head-stripe-rows '{raw}'"))?,
                );
            }
            "--shard-latent-up" => shard_latent_up = true,
            "--pretranspose-w2" => pretranspose_w2 = true,
            "--from-safetensors" => {
                let _ = args.next();
                bail!(
                    "--from-safetensors is not supported by pack_ncbin_tp; pack a single-node .ncbin with pack_ncbin first and pass --src"
                );
            }
            "-h" | "--help" => {
                println!(
                    "usage: pack_ncbin_tp --src <single.ncbin> --out-dir <dir> [--replicate-groups shared,dense,gdp_wo,dsa_wo] [--shard-lm-head] [--lm-head-stripe-rows N] [--shard-latent-up] [--pretranspose-w2]"
                );
                return Ok(());
            }
            other => bail!("unknown argument '{other}'"),
        }
    }

    let src = src.context("missing --src <single.ncbin>")?;
    let out_dir = out_dir.context("missing --out-dir <dir>")?;
    let resolved_stripe_rows = match (shard_lm_head, lm_head_stripe_rows) {
        (true, Some(n)) => n,
        (true, None) => DEFAULT_LM_HEAD_STRIPE_ROWS,
        (false, Some(n)) if n != 0 => {
            bail!("--lm-head-stripe-rows requires --shard-lm-head");
        }
        (false, _) => 0,
    };

    let t0 = Instant::now();
    let manifests = shard_ncbin_to_tp2_with_options(
        &src,
        &out_dir,
        TpShardOptions {
            replicate_groups,
            shard_lm_head,
            lm_head_stripe_rows: resolved_stripe_rows,
            shard_latent_up,
            pretranspose_w2,
        },
    )?;
    let elapsed = t0.elapsed().as_secs_f64();
    if manifests.len() != 2 {
        bail!("expected 2 TP2 manifests, got {}", manifests.len());
    }

    let mut total_bytes = 0u64;
    let mut rank_lines = Vec::with_capacity(2);
    for (rank, manifest) in manifests.iter().enumerate() {
        let path = out_dir.join(format!("rank{rank}.ncbin"));
        let size = std::fs::metadata(&path)?.len();
        total_bytes += size;
        let cfg = &manifest.config;
        rank_lines.push(format!(
            "  rank{rank}: {} ({:.2} GiB, {} entries, w2_col_major={} lm_head_stripe_rows={} local config gdp_qk_heads={} gdp_v_heads={} dsa_heads={} dense_ffn={} moe_inter={})",
            path.display(),
            size as f64 / (1024.0 * 1024.0 * 1024.0),
            manifest.entries.len(),
            manifest.w2_col_major,
            manifest.tp_lm_head_stripe_rows,
            cfg.gdp_n_qk_heads,
            cfg.gdp_n_v_heads,
            cfg.dsa_n_heads,
            cfg.dense_ffn_hidden_dim,
            cfg.moe_expert_hidden_dim,
        ));
    }

    let entries = manifests[0].entries.len();
    let cfg = &manifests[0].config;
    let groups_display = if manifests[0].tp_replicated_groups.is_empty() {
        "(none)".to_string()
    } else {
        manifests[0].tp_replicated_groups.join(", ")
    };
    println!(
        "PACKED TP2 OK: 2 ranks, {entries} entries/rank, {:.2} GiB total, {:.1}s, tp_replicated_groups=[{groups_display}], shard_lm_head={shard_lm_head}, lm_head_stripe_rows={}, shard_latent_up={shard_latent_up}, pretranspose_w2={pretranspose_w2}, w2_col_major={}",
        total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        elapsed,
        manifests[0].tp_lm_head_stripe_rows,
        manifests[0].w2_col_major,
    );
    for line in rank_lines {
        println!("{line}");
    }
    println!(
        "  local config validation: OK (gdp_n_qk_heads={} gdp_n_v_heads={} dsa_n_heads={} dense_ffn_hidden_dim={} moe_expert_hidden_dim={})",
        cfg.gdp_n_qk_heads,
        cfg.gdp_n_v_heads,
        cfg.dsa_n_heads,
        cfg.dense_ffn_hidden_dim,
        cfg.moe_expert_hidden_dim,
    );
    println!(
        "  tp_replicated_groups: [{}]",
        manifests[0].tp_replicated_groups.join(", ")
    );
    Ok(())
}
