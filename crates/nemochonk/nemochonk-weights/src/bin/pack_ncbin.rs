use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use nemochonk_core::LmHeadQuant;
use nemochonk_weights::ncbin::{PackNcBinOptions, pack_checkpoint_to_ncbin_with_opts};

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let mut args = std::env::args().skip(1);
    let mut model_dir: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut lm_head = LmHeadQuant::Fp8TargetNvfp4Draft;
    let mut include_mtp = true;
    let mut pretranspose_w2 = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model-dir" => model_dir = Some(PathBuf::from(args.next().context("--model-dir")?)),
            "--out-dir" => out_dir = Some(PathBuf::from(args.next().context("--out-dir")?)),
            "--lm-head" => {
                let v = args.next().context("--lm-head")?;
                lm_head = match v.as_str() {
                    "bf16" => LmHeadQuant::Bf16,
                    "fp8" | "fp8+nvfp4" => LmHeadQuant::Fp8TargetNvfp4Draft,
                    "nvfp4" => LmHeadQuant::Nvfp4,
                    other => bail!("unknown --lm-head '{other}' (expected bf16|fp8|nvfp4)"),
                };
            }
            "--no-mtp" => include_mtp = false,
            "--pretranspose-w2" => pretranspose_w2 = true,
            other => bail!("unknown argument '{other}'"),
        }
    }

    let model_dir = model_dir.context("missing --model-dir")?;
    let out_dir = out_dir.context("missing --out-dir")?;
    std::fs::create_dir_all(&out_dir)?;

    let ncbin_path = out_dir.join("nemochonk_nano_95b_nvfp4.ncbin");
    let t0 = Instant::now();
    let manifest = pack_checkpoint_to_ncbin_with_opts(
        &model_dir,
        &ncbin_path,
        PackNcBinOptions {
            lm_head_quant: lm_head,
            include_mtp,
            pretranspose_w2,
        },
    )?;
    let elapsed = t0.elapsed().as_secs_f64();

    for fname in ["params.json", "tekken.json"] {
        let src = model_dir.join(fname);
        if src.exists() {
            std::fs::copy(&src, out_dir.join(fname))
                .with_context(|| format!("copy {fname}"))?;
        }
    }

    let total_bytes = std::fs::metadata(&ncbin_path)?.len();
    println!(
        "PACKED OK: {} ({:.2} GiB, {} tensors, {:.1}s)",
        ncbin_path.display(),
        total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        manifest.entries.len(),
        elapsed
    );
    Ok(())
}
