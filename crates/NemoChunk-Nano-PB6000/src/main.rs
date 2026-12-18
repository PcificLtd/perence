use nemochunk_nano_pb6000::PRO6000_TOTAL_VRAM_BYTES;
use nemochunk_nano_pb6000::live_gpu_ffi::PrefixCacheMode;
use nemochunk_nano_pb6000::model_config::KvCacheDType;
use nemochunk_nano_pb6000::server::{ServerConfig, run_server};
use nemochunk_nano_pb6000::vram_planner::{
    ContextPreset, Pro6000VramRequest, compute_pro6000_roofline, plan_pro6000_vram,
};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt::init();

    let mut cfg = ServerConfig::pro6000_default();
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
            "--ncbin" => {
                cfg.ncbin_path = args.next();
            }
            "--tekken" => {
                cfg.tekken_path = args.next();
            }
            "--shm-path" => {
                cfg.shm_path = args.next();
            }
            "--context" => {
                if let Some(v) = args.next()
                    && let Some(preset) = ContextPreset::parse_str(&v)
                {
                    cfg.context_preset = preset;
                }
            }
            "--slots" => {
                if let Some(v) = args.next() {
                    cfg.max_concurrent_slots = v.parse()?;
                }
            }
            "--no-mtp" => {
                cfg.enable_mtp = false;
            }
            "--kv-bf16" => {
                cfg.kv_dtype = KvCacheDType::Bf16;
            }
            "--prefix-cache" => {
                let raw = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--prefix-cache requires gpu|host|off"))?;
                cfg.prefix_cache_mode = PrefixCacheMode::parse_str(&raw).ok_or_else(|| {
                    anyhow::anyhow!(
                        "invalid --prefix-cache value '{raw}'; expected gpu, host, or off"
                    )
                })?;
            }
            "--plan" => {
                dry_plan = true;
            }
            _ => {}
        }
    }

    let plan = plan_pro6000_vram(Pro6000VramRequest {
        total_vram_bytes: PRO6000_TOTAL_VRAM_BYTES,
        model_weights_bytes: 54 * 1024 * 1024 * 1024,
        max_seq_len: cfg.context_preset.tokens(),
        max_concurrent_slots: cfg.max_concurrent_slots,
        kv_dtype: cfg.kv_dtype,
        enable_mtp: cfg.enable_mtp,
        enable_vision: true,
    })?;
    let roofline = compute_pro6000_roofline(0.80, 2.4);

    if dry_plan {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "vram_plan": plan,
                "roofline": roofline,
                "ncbin_path": cfg.ncbin_path,
            }))?
        );
        return Ok(());
    }

    run_server(cfg).await
}
