use muse_glimmer_5090::RTX5090_USABLE_VRAM_BYTES;
use muse_glimmer_5090::model_config::{KvCacheDType, ReasoningEffort};
use muse_glimmer_5090::server::{ServerConfig, run_server};
use muse_glimmer_5090::vram_planner::{
    ContextPreset, Muse5090VramRequest, compute_muse5090_roofline, plan_muse5090_vram,
};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt::init();

    let mut cfg = ServerConfig::rtx5090_default();
    if let Ok(v) = std::env::var("MG5090_CONTEXT") {
        cfg.context_preset = ContextPreset::parse_str(&v).ok_or_else(|| {
            anyhow::anyhow!(
                "invalid MG5090_CONTEXT '{v}': expected one of 64k, 128k, 256k, 300k, 512k, 1m"
            )
        })?;
    }
    if let Ok(v) = std::env::var("MG5090_TEMPERATURE") {
        cfg.default_temperature = v.parse::<f32>()?.max(0.0);
    }
    if let Ok(v) = std::env::var("MG5090_TOP_P") {
        cfg.default_top_p = v.parse::<f32>()?.clamp(0.0, 1.0);
    }
    if let Ok(v) = std::env::var("MG5090_TOP_K") {
        let raw: i64 = v.parse()?;
        cfg.default_top_k = if raw <= 0 { 0 } else { (raw as usize).min(256) };
    }
    if let Ok(v) = std::env::var("MG5090_MIN_P") {
        cfg.default_min_p = v.parse::<f32>()?.clamp(0.0, 1.0);
    }
    if let Ok(v) = std::env::var("MG5090_REPETITION_PENALTY") {
        cfg.default_repetition_penalty = v.parse::<f32>()?.clamp(0.1, 10.0);
    }
    if let Ok(v) = std::env::var("MG5090_REASONING_EFFORT") {
        cfg.default_reasoning_effort = ReasoningEffort::parse(&v).ok_or_else(|| {
            anyhow::anyhow!(
                "invalid MG5090_REASONING_EFFORT '{v}': expected one of low, medium, high, xhigh"
            )
        })?;
    }

    let mut dry_plan = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--host" => {
                if let Some(v) = args.next() {
                    cfg.host = v;
                }
            }
            "--port" => {
                if let Some(v) = args.next() {
                    cfg.port = v.parse()?;
                }
            }
            "--mgbin" => {
                cfg.mgbin_path = args.next();
            }
            "--tokenizer" => {
                cfg.tokenizer_path = args.next();
            }
            "--shm-path" => {
                cfg.shm_path = args.next();
            }
            "--context" => {
                if let Some(v) = args.next() {
                    cfg.context_preset = ContextPreset::parse_str(&v).ok_or_else(|| {
                        anyhow::anyhow!(
                            "invalid --context '{v}': expected one of 64k, 128k, 256k, 300k, 512k, 1m"
                        )
                    })?;
                }
            }
            "--slots" => {
                if let Some(v) = args.next() {
                    cfg.max_concurrent_slots = v.parse()?;
                }
            }
            "--temperature" => {
                if let Some(v) = args.next() {
                    cfg.default_temperature = v.parse::<f32>()?.max(0.0);
                }
            }
            "--top-p" => {
                if let Some(v) = args.next() {
                    cfg.default_top_p = v.parse::<f32>()?.clamp(0.0, 1.0);
                }
            }
            "--top-k" => {
                if let Some(v) = args.next() {
                    let raw: i64 = v.parse()?;
                    cfg.default_top_k = if raw <= 0 { 0 } else { (raw as usize).min(256) };
                }
            }
            "--min-p" => {
                if let Some(v) = args.next() {
                    cfg.default_min_p = v.parse::<f32>()?.clamp(0.0, 1.0);
                }
            }
            "--repetition-penalty" => {
                if let Some(v) = args.next() {
                    cfg.default_repetition_penalty = v.parse::<f32>()?.clamp(0.1, 10.0);
                }
            }
            "--reasoning-effort" => {
                if let Some(v) = args.next() {
                    cfg.default_reasoning_effort = ReasoningEffort::parse(&v).ok_or_else(|| {
                        anyhow::anyhow!(
                            "invalid --reasoning-effort '{v}': expected one of low, medium, high, xhigh"
                        )
                    })?;
                }
            }
            "--greedy" | "--no-sample" => {
                cfg.default_do_sample = false;
                cfg.default_temperature = 0.0;
            }
            "--no-dflash2" => {
                cfg.enable_dflash2 = false;
            }
            "--prefix-cache" => {
                if let Some(v) = args.next() {
                    cfg.prefix_cache_mode =
                        muse_glimmer_5090::live_gpu_ffi::PrefixCacheMode::parse_str(&v).ok_or_else(
                            || anyhow::anyhow!("invalid --prefix-cache '{v}': gpu|host|off"),
                        )?;
                }
            }
            "--swa-bf16" => {
                cfg.swa_dtype = KvCacheDType::Bf16;
            }
            "--kv-bf16" => {
                cfg.kv_dtype = KvCacheDType::Bf16;
                cfg.swa_dtype = KvCacheDType::Bf16;
            }
            "--plan" => {
                dry_plan = true;
            }
            other => {
                anyhow::bail!("unknown argument '{other}'");
            }
        }
    }

    let plan = plan_muse5090_vram(Muse5090VramRequest {
        total_vram_bytes: RTX5090_USABLE_VRAM_BYTES,
        model_weights_bytes: 19_271_653_736,
        max_seq_len: cfg.context_preset.tokens(),
        max_concurrent_slots: cfg.max_concurrent_slots,
        kv_dtype: cfg.kv_dtype,
        swa_dtype: cfg.swa_dtype,
        enable_dflash2: cfg.enable_dflash2,
        enable_vision_scratch: true,
    })?;
    let roofline = compute_muse5090_roofline(0.85, 4.0);

    if dry_plan {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "vram_plan": plan,
                "roofline": roofline,
                "mgbin_path": cfg.mgbin_path,
                "default_sampling": {
                    "temperature": cfg.default_temperature,
                    "top_p": cfg.default_top_p,
                    "top_k": cfg.default_top_k,
                    "min_p": cfg.default_min_p,
                    "repetition_penalty": cfg.default_repetition_penalty,
                    "do_sample": cfg.default_do_sample,
                    "reasoning_effort": cfg.default_reasoning_effort.as_str(),
                    "reasoning_effort_options": ["low", "medium", "high", "xhigh"],
                }
            }))?
        );
        return Ok(());
    }

    run_server(cfg).await
}
