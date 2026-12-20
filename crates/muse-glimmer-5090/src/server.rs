use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

use crate::blind_cache::{BlindRunCache, MAX_BLIND_RUN_TTL_SECS, RunKey};
use crate::host_caps::{compute_host_budget, detect_effective_cpus, detect_effective_ram_bytes};
use crate::live_gpu_ffi::{
    LiveGpuEngine, PrefixCacheMode, RequestPriority, SamplingParams, VisionInputBatch,
    WorkerEvent, WorkerHandle, rolling_tenant_prefix_hashes_64, spawn_gpu_worker_with_mode,
};
use crate::model_config::{
    DEFAULT_MIN_P, DEFAULT_REASONING_EFFORT, DEFAULT_REPETITION_PENALTY, DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K, DEFAULT_TOP_P, IMAGE_TOKEN_ID, KvCacheDType, MODEL_ID, MuseStreamSplitter,
    ReasoningEffort, StreamDelta, VIDEO_TOKEN_ID, append_response_format_instruction,
    render_chat_prompt, split_muse_stream_output,
};
use crate::tokenizer::{MuseTokenizer, TokenChunkCache};
use crate::vision::{
    VisionEmbedCache, build_vision_prep_plan, decode_image_data_url, preprocess_video_frame_urls,
};
use crate::vram_planner::ContextPreset;
use crate::ws_wire::{
    WsOpcode, decode_client_frame, derive_ws_accept_key, encode_server_frame,
    encode_server_text_frame, encode_ws_close_code,
};

static NEXT_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_SEED: AtomicU64 = AtomicU64::new(0x9e37_79b9_7f4a_7c15);

fn next_id(prefix: &str) -> String {
    format!("{prefix}_{}", NEXT_ID.fetch_add(1, Ordering::Relaxed))
}

fn next_random_seed() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(1);
    let seq = NEXT_SEED.fetch_add(0xbf58_476d_1ce4_e5b9, Ordering::Relaxed);
    let mut z = nanos ^ seq;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

struct CancelGuard(Arc<AtomicBool>);
impl Drop for CancelGuard {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub model_alias: String,
    pub mgbin_path: Option<String>,
    pub tokenizer_path: Option<String>,
    pub shm_path: Option<String>,
    pub context_preset: ContextPreset,
    pub max_concurrent_slots: usize,
    pub kv_dtype: KvCacheDType,
    pub swa_dtype: KvCacheDType,
    pub enable_dflash2: bool,
    pub prefix_cache_mode: PrefixCacheMode,
    pub default_temperature: f32,
    pub default_top_p: f32,
    pub default_top_k: usize,
    pub default_min_p: f32,
    pub default_repetition_penalty: f32,
    pub default_do_sample: bool,
    pub default_reasoning_effort: ReasoningEffort,
}

impl ServerConfig {
    pub fn rtx5090_default() -> Self {
        Self {
            host: "0.0.0.0".to_string(),
            port: 8000,
            model_alias: MODEL_ID.to_string(),
            mgbin_path: None,
            tokenizer_path: None,
            shm_path: Some("/dev/shm/perence_telemetry.shm".to_string()),
            context_preset: ContextPreset::Ctx512K,
            max_concurrent_slots: 32,
            kv_dtype: KvCacheDType::Fp8E4M3,
            swa_dtype: KvCacheDType::Fp8E4M3,
            enable_dflash2: true,
            prefix_cache_mode: PrefixCacheMode::Gpu,
            default_temperature: DEFAULT_TEMPERATURE,
            default_top_p: DEFAULT_TOP_P,
            default_top_k: DEFAULT_TOP_K,
            default_min_p: DEFAULT_MIN_P,
            default_repetition_penalty: DEFAULT_REPETITION_PENALTY,
            default_do_sample: true,
            default_reasoning_effort: DEFAULT_REASONING_EFFORT,
        }
    }
}

#[derive(Default)]
struct ResponseHistoryStore {
    order: VecDeque<(String, String)>,
    map: HashMap<(String, String), (Option<String>, Vec<Value>)>,
}

impl ResponseHistoryStore {
    fn insert(&mut self, tenant: &str, run_id: Option<String>, rid: &str, msgs: Vec<Value>) {
        let key = (tenant.to_string(), rid.to_string());
        if !self.map.contains_key(&key) {
            while self.order.len() >= 256 {
                if let Some(old) = self.order.pop_front() {
                    self.map.remove(&old);
                }
            }
            self.order.push_back(key.clone());
        }
        self.map.insert(key, (run_id, msgs));
    }

    fn get(&self, tenant: &str, rid: &str) -> Option<Vec<Value>> {
        self.map
            .get(&(tenant.to_string(), rid.to_string()))
            .map(|(_, m)| m.clone())
    }

    fn purge_run(&mut self, tenant: &str, run_id: &str) -> usize {
        let before = self.map.len();
        self.map
            .retain(|(t, _), (r, _)| !(t == tenant && r.as_deref() == Some(run_id)));
        self.order.retain(|k| self.map.contains_key(k));
        before - self.map.len()
    }
}

struct LiveRuntime {
    worker: WorkerHandle,
    tokenizer: Arc<MuseTokenizer>,
    response_history: Mutex<ResponseHistoryStore>,
    blind_cache: Mutex<BlindRunCache>,
}

struct HttpHead {
    method: String,
    path: String,
    content_length: usize,
    ws_key: Option<String>,
    ws_protocol: Option<String>,
    tenant_id: String,
    zdr: bool,
    run_id: Option<String>,
    cache_key: Option<Vec<u8>>,
    cache_ttl_secs: u64,
    priority: RequestPriority,
}

fn parse_http_head(raw: &[u8]) -> Option<(HttpHead, usize)> {
    let end = raw.windows(4).position(|w| w == b"\r\n\r\n")?;
    let head_str = std::str::from_utf8(&raw[..end]).ok()?;
    let mut lines = head_str.split("\r\n");
    let req_line = lines.next()?;
    let mut parts = req_line.split_whitespace();
    let method = parts.next()?.to_string();
    let full_path = parts.next()?.to_string();
    let path = full_path.split('?').next().unwrap_or(&full_path).to_string();

    let mut head = HttpHead {
        method,
        path,
        content_length: 0,
        ws_key: None,
        ws_protocol: None,
        tenant_id: "default".to_string(),
        zdr: false,
        run_id: None,
        cache_key: None,
        cache_ttl_secs: MAX_BLIND_RUN_TTL_SECS,
        priority: RequestPriority::Interactive,
    };
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let vt = v.trim();
            match kl.as_str() {
                "content-length" => head.content_length = vt.parse().unwrap_or(0),
                "sec-websocket-key" => head.ws_key = Some(vt.to_string()),
                "sec-websocket-protocol" => {
                    if let Some(first) = vt.split(',').next() {
                        head.ws_protocol = Some(first.trim().to_string());
                    }
                }
                "x-perence-tenant-id" => {
                    if !vt.is_empty() {
                        head.tenant_id = vt.to_string();
                    }
                }
                "x-perence-run-id" => {
                    if !vt.is_empty() {
                        head.run_id = Some(vt.to_string());
                    }
                }
                "x-perence-zdr" => {
                    head.zdr = vt.eq_ignore_ascii_case("true") || vt == "1";
                }
                "x-perence-cache-key" => {
                    if !vt.is_empty() {
                        head.cache_key = Some(vt.as_bytes().to_vec());
                    }
                }
                "x-perence-cache-ttl" => {
                    if let Ok(sec) = vt.parse::<u64>() {
                        head.cache_ttl_secs = sec.clamp(1, MAX_BLIND_RUN_TTL_SECS);
                    }
                }
                "x-perence-priority"
                    if vt.eq_ignore_ascii_case("background")
                        || vt.eq_ignore_ascii_case("batch") =>
                {
                    head.priority = RequestPriority::Background;
                }
                _ => {}
            }
        }
    }
    Some((head, end + 4))
}

async fn write_json(socket: &mut TcpStream, status: &str, body: &Value) -> Result<()> {
    let payload = serde_json::to_vec(body)?;
    let hdr = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        payload.len()
    );
    socket.write_all(hdr.as_bytes()).await?;
    socket.write_all(&payload).await?;
    Ok(())
}

pub async fn run_server(cfg: ServerConfig) -> Result<()> {
    let t_boot = Instant::now();
    let tok_path = cfg.tokenizer_path.clone();
    let tok_handle = std::thread::spawn(move || -> Result<Arc<MuseTokenizer>> {
        let p = tok_path.ok_or_else(|| {
            anyhow::anyhow!("missing --tokenizer path (refusing silent byte fallback in production)")
        })?;
        let tok = MuseTokenizer::from_tokenizer_json(&p)
            .with_context(|| format!("failed to load tokenizer from '{p}'"))?;
        Ok(Arc::new(tok))
    });

    let eng = Arc::new(LiveGpuEngine::open(
        cfg.mgbin_path.as_deref().unwrap_or(""),
        cfg.context_preset.tokens(),
        cfg.max_concurrent_slots,
        cfg.kv_dtype,
        cfg.swa_dtype,
        cfg.enable_dflash2,
    )?);

    let tokenizer = tok_handle.join().expect("tokenizer thread")?;
    let budget = compute_host_budget(
        detect_effective_cpus(),
        detect_effective_ram_bytes(),
        eng.swa_slot_bytes().max(1),
        true,
    );
    let worker = spawn_gpu_worker_with_mode(Arc::clone(&eng), cfg.prefix_cache_mode);
    let runtime = Arc::new(LiveRuntime {
        worker,
        tokenizer,
        response_history: Mutex::new(ResponseHistoryStore::default()),
        blind_cache: Mutex::new(BlindRunCache::new(budget.blind_cache_max_bytes)),
    });

    let addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&addr).await?;
    tracing::info!(
        addr = %addr,
        boot_wall_ms = t_boot.elapsed().as_secs_f64() * 1000.0,
        engine_boot_ms = eng.boot_total_ms,
        engine_h2d_ms = eng.boot_h2d_ms,
        context = cfg.context_preset.tokens(),
        slots = cfg.max_concurrent_slots,
        dflash2 = cfg.enable_dflash2,
        default_temp = cfg.default_temperature,
        default_top_p = cfg.default_top_p,
        default_top_k = cfg.default_top_k,
        default_min_p = cfg.default_min_p,
        default_reasoning_effort = cfg.default_reasoning_effort.as_str(),
        "muse-glimmer-5090 ready"
    );

    let cfg = Arc::new(cfg);
    loop {
        let (socket, _) = listener.accept().await?;
        let _ = socket.set_nodelay(true);
        let cfg_c = Arc::clone(&cfg);
        let rt_c = Arc::clone(&runtime);
        tokio::spawn(async move {
            let _ = handle_connection(socket, cfg_c, rt_c).await;
        });
    }
}

pub fn parse_reasoning_effort_with_default(
    v: &Value,
    default_effort: ReasoningEffort,
) -> std::result::Result<ReasoningEffort, String> {
    let raw_opt = v
        .get("reasoning_effort")
        .or_else(|| v.pointer("/chat_template_kwargs/reasoning_effort"))
        .or_else(|| v.pointer("/reasoning/effort"))
        .and_then(|x| x.as_str());
    match raw_opt {
        None => Ok(default_effort),
        Some(raw) => ReasoningEffort::parse(raw).ok_or_else(|| {
            format!("invalid reasoning_effort '{raw}': expected one of low, medium, high, xhigh")
        }),
    }
}

pub fn parse_reasoning_effort(v: &Value) -> ReasoningEffort {
    parse_reasoning_effort_with_default(v, DEFAULT_REASONING_EFFORT)
        .unwrap_or(DEFAULT_REASONING_EFFORT)
}

pub fn parse_sampling_with_defaults(v: &Value, cfg: &ServerConfig) -> SamplingParams {
    let do_sample = v
        .get("do_sample")
        .and_then(|x| x.as_bool())
        .unwrap_or(cfg.default_do_sample);
    let temperature = v
        .get("temperature")
        .and_then(|x| x.as_f64())
        .map(|x| (x as f32).max(0.0))
        .unwrap_or(cfg.default_temperature);
    let top_p = v
        .get("top_p")
        .and_then(|x| x.as_f64())
        .map(|x| (x as f32).clamp(0.0, 1.0))
        .unwrap_or(cfg.default_top_p);
    let top_k = match v.get("top_k") {
        Some(x) if x.as_i64().is_some_and(|k| k <= 0) => 0,
        Some(x) => x.as_u64().map(|k| (k as usize).min(256)).unwrap_or(cfg.default_top_k),
        None => cfg.default_top_k,
    };
    let min_p = v
        .get("min_p")
        .and_then(|x| x.as_f64())
        .map(|x| (x as f32).clamp(0.0, 1.0))
        .unwrap_or(cfg.default_min_p);
    let repetition_penalty = v
        .get("repetition_penalty")
        .and_then(|x| x.as_f64())
        .map(|x| (x as f32).clamp(0.1, 10.0))
        .unwrap_or(cfg.default_repetition_penalty);
    let frequency_penalty = v
        .get("frequency_penalty")
        .and_then(|x| x.as_f64())
        .map(|x| (x as f32).clamp(-4.0, 4.0))
        .unwrap_or(0.0);
    let presence_penalty = v
        .get("presence_penalty")
        .and_then(|x| x.as_f64())
        .map(|x| (x as f32).clamp(-4.0, 4.0))
        .unwrap_or(0.0);
    let seed = v
        .get("seed")
        .and_then(|x| x.as_u64())
        .unwrap_or_else(|| {
            if !do_sample || temperature <= 1e-5 {
                42
            } else {
                next_random_seed()
            }
        });
    SamplingParams {
        temperature,
        top_p,
        top_k,
        min_p,
        repetition_penalty,
        frequency_penalty,
        presence_penalty,
        do_sample,
        seed,
        max_new_tokens: v
            .get("max_completion_tokens")
            .or_else(|| v.get("max_output_tokens"))
            .or_else(|| v.get("max_tokens"))
            .and_then(|x| x.as_u64())
            .map(|x| (x as usize).clamp(1, 32_768))
            .unwrap_or(512),
        stop_eos: !v
            .get("ignore_eos")
            .and_then(|x| x.as_bool())
            .unwrap_or(false),
    }
}

pub fn parse_sampling(v: &Value) -> SamplingParams {
    parse_sampling_with_defaults(v, &ServerConfig::rtx5090_default())
}

async fn handle_connection(
    mut socket: TcpStream,
    cfg: Arc<ServerConfig>,
    rt: Arc<LiveRuntime>,
) -> Result<()> {
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let (head, body_start) = loop {
        if let Some(res) = parse_http_head(&buf) {
            break res;
        }
        if buf.len() > 64 * 1024 {
            return Ok(());
        }
        let n = socket.read(&mut tmp).await?;
        if n == 0 {
            return Ok(());
        }
        buf.extend_from_slice(&tmp[..n]);
    };

    while buf.len() < body_start + head.content_length {
        if head.content_length > 32 * 1024 * 1024 {
            return Ok(());
        }
        let n = socket.read(&mut tmp).await?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
    }
    let body_bytes = &buf[body_start..(body_start + head.content_length).min(buf.len())];

    match (head.method.as_str(), head.path.as_str()) {
        ("GET", "/health") => {
            let st = rt.worker.stats.lock().unwrap().clone();
            write_json(
                &mut socket,
                "200 OK",
                &json!({
                    "status": "ok",
                    "model": cfg.model_alias,
                    "max_seq_len": cfg.context_preset.tokens(),
                    "max_concurrent_slots": cfg.max_concurrent_slots,
                    "active_slots": st.active_slots,
                    "dflash2": cfg.enable_dflash2,
                    "vision": rt.worker.engine.vis_loaded(),
                    "boot_total_ms": st.boot_total_ms,
                    "boot_h2d_ms": st.boot_h2d_ms,
                    "effective_cpus": st.effective_cpus,
                    "effective_ram_mib": st.effective_ram_mib,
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
                }),
            )
            .await
        }
        ("GET", "/v1/models") => {
            write_json(
                &mut socket,
                "200 OK",
                &json!({
                    "object": "list",
                    "data": [{
                        "id": cfg.model_alias,
                        "object": "model",
                        "owned_by": "perence",
                        "max_model_len": cfg.context_preset.tokens(),
                    }]
                }),
            )
            .await
        }
        ("GET", "/metrics") => {
            let st = rt.worker.stats.lock().unwrap().clone();
            write_json(
                &mut socket,
                "200 OK",
                &json!({
                    "active_slots": st.active_slots,
                    "pending_gen": st.pending_gen,
                    "pending_warm": st.pending_warm,
                    "total_prompt_tokens": st.total_prompt_tokens,
                    "total_completion_tokens": st.total_completion_tokens,
                    "total_cancelled": st.total_cancelled,
                    "loop_breaks": st.loop_breaks,
                    "loop_stops": st.loop_stops,
                    "dflash_accepted_tokens": st.dflash_accepted_tokens,
                    "dflash_rounds": st.dflash_rounds,
                    "sm_profile": st.sm_profile,
                    "cached_snapshots": st.cached_snapshots,
                    "max_host_snaps": st.max_host_snaps,
                    "last_ttft_ms": st.last_ttft_ms,
                    "boot_total_ms": st.boot_total_ms,
                    "boot_h2d_ms": st.boot_h2d_ms,
                    "effective_cpus": st.effective_cpus,
                    "effective_ram_mib": st.effective_ram_mib,
                    "df_graph_hits": st.df_graph_hits,
                    "df_graph_misses": st.df_graph_misses,
                    "bdf_fallbacks": st.bdf_fallbacks,
                    "ecu_regime": st.ecu_regime,
                }),
            )
            .await
        }
        ("DELETE", p) if p.starts_with("/v1/cache/run/") => {
            let run_id = p.trim_start_matches("/v1/cache/run/").to_string();
            let rkey = RunKey::new(&head.tenant_id, &run_id);
            rt.worker.fence.delete_run(rkey, MAX_BLIND_RUN_TTL_SECS);
            let blind_removed = rt.blind_cache.lock().unwrap().erase_run(rkey);
            let hist_removed = rt
                .response_history
                .lock()
                .unwrap()
                .purge_run(&head.tenant_id, &run_id);
            let removed = rt
                .worker
                .delete_run_cache(head.tenant_id.clone(), run_id.clone())
                .await
                .unwrap_or(0);
            write_json(
                &mut socket,
                "200 OK",
                &json!({
                    "deleted": true,
                    "tenant_id": head.tenant_id,
                    "run_id": run_id,
                    "snapshots_removed": removed,
                    "blind_objects_removed": blind_removed,
                    "history_removed": hist_removed,
                }),
            )
            .await
        }
        ("GET", "/v1/responses" | "/v1/realtime" | "/v1/ws" | "/v1/ws/prefill" | "/v1/ws/session") => {
            let Some(key) = head.ws_key.as_deref() else {
                return write_json(
                    &mut socket,
                    "400 Bad Request",
                    &json!({"error": "missing Sec-WebSocket-Key"}),
                )
                .await;
            };
            let accept = derive_ws_accept_key(key);
            let proto_hdr = head
                .ws_protocol
                .as_deref()
                .map(|p| format!("Sec-WebSocket-Protocol: {p}\r\n"))
                .unwrap_or_default();
            let resp = format!(
                "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n{proto_hdr}\r\n"
            );
            socket.write_all(resp.as_bytes()).await?;
            match head.path.as_str() {
                "/v1/responses" => {
                    handle_responses_ws(&mut socket, &cfg, &rt, &head.tenant_id, head.zdr).await
                }
                "/v1/realtime" | "/v1/ws" => {
                    handle_realtime_ws(&mut socket, &cfg, &rt, &head.tenant_id, head.zdr).await
                }
                _ => handle_opencode_ws(&mut socket, &cfg, &rt, &head.tenant_id, head.zdr).await,
            }
        }
        ("POST", "/v1/chat/completions") => {
            handle_chat_completions(&mut socket, &cfg, &rt, body_bytes, &head).await
        }
        ("POST", "/v1/completions") => {
            handle_completions(&mut socket, &cfg, &rt, body_bytes, &head).await
        }
        ("POST", "/v1/responses") => {
            handle_responses_http(&mut socket, &cfg, &rt, body_bytes, &head).await
        }
        _ => write_json(&mut socket, "404 Not Found", &json!({"error": "not found"})).await,
    }
}

type EncodedMedia = (Vec<u16>, usize, Vec<(bool, usize)>);
type PreparedPrompt = (Vec<u32>, Option<Vec<u64>>, Option<VisionInputBatch>);

fn extract_and_encode_vision_for_messages(
    rt: &Arc<LiveRuntime>,
    msgs: &[Value],
) -> Result<(Vec<Value>, Option<EncodedMedia>)> {
    let mut media_items: Vec<(bool, crate::vision::PreprocessedMedia)> = Vec::new();
    let mut new_msgs = Vec::with_capacity(msgs.len());
    for m in msgs {
        let Some(arr) = m.get("content").and_then(|v| v.as_array()) else {
            new_msgs.push(m.clone());
            continue;
        };
        let mut nm = m.clone();
        let mut new_parts = Vec::with_capacity(arr.len());
        for part in arr {
            let ty = part.get("type").and_then(|v| v.as_str()).unwrap_or("");
            if matches!(ty, "image_url" | "input_image" | "image") {
                let url = part
                    .get("image_url")
                    .and_then(|v| v.as_str().or_else(|| v.get("url").and_then(|u| u.as_str())))
                    .or_else(|| part.get("url").and_then(|v| v.as_str()));
                if let Some(u) = url {
                    let media = decode_image_data_url(u, 4096)?;
                    let cnt = media.merged_tokens;
                    media_items.push((false, media));
                    let mut p = part.clone();
                    p["__mg_tokens"] = json!(cnt);
                    new_parts.push(p);
                    continue;
                }
            } else if matches!(ty, "video_url" | "input_video" | "video") {
                let frames_opt = part.get("frames").and_then(|v| v.as_array()).map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(|s| s.to_string()))
                        .collect::<Vec<_>>()
                });
                if let Some(frames) = frames_opt
                    && !frames.is_empty()
                {
                    let media = preprocess_video_frame_urls(&frames)?;
                    let cnt = media.merged_tokens;
                    media_items.push((true, media));
                    let mut p = part.clone();
                    p["__mg_tokens"] = json!(cnt);
                    new_parts.push(p);
                    continue;
                }
            }
            new_parts.push(part.clone());
        }
        nm["content"] = Value::Array(new_parts);
        new_msgs.push(nm);
    }
    if media_items.is_empty() {
        return Ok((msgs.to_vec(), None));
    }
    if !rt.worker.engine.vis_loaded() {
        anyhow::bail!("vision weights not loaded in current .mgbin");
    }
    let mut all_embeds: Vec<u16> = Vec::new();
    let mut counts: Vec<(bool, usize)> = Vec::with_capacity(media_items.len());
    let mut total_vis = 0usize;
    for (is_vid, media) in media_items {
        if let Some((n_tok, cached)) = VisionEmbedCache::global().lock().unwrap().get(media.content_hash) {
            all_embeds.extend_from_slice(&cached);
            counts.push((is_vid, n_tok));
            total_vis += n_tok;
            continue;
        }
        let plan = build_vision_prep_plan(&[media.grid_thw]);
        let (embeds, n_tok) = rt.worker.engine.encode_vision(&media.patches_f32, &plan, false)?;
        VisionEmbedCache::global()
            .lock()
            .unwrap()
            .insert(media.content_hash, n_tok, embeds.clone());
        all_embeds.extend_from_slice(&embeds);
        counts.push((is_vid, n_tok));
        total_vis += n_tok;
    }
    Ok((new_msgs, Some((all_embeds, total_vis, counts))))
}

fn expand_mm_placeholders_and_map(
    ids: Vec<u32>,
    vis_opt: Option<EncodedMedia>,
) -> (Vec<u32>, Option<VisionInputBatch>) {
    let Some((embeds_bf16, n_vis_tokens, counts)) = vis_opt else {
        return (ids, None);
    };
    let mut out_ids = Vec::with_capacity(ids.len() + n_vis_tokens);
    let mut mm_pos_map = Vec::with_capacity(ids.len() + n_vis_tokens);
    let mut ci = 0usize;
    let mut vi = 0usize;
    for tok in ids {
        if (tok == IMAGE_TOKEN_ID || tok == VIDEO_TOKEN_ID) && ci < counts.len() {
            let (is_vid, cnt) = counts[ci];
            ci += 1;
            let rep_tok = if is_vid { VIDEO_TOKEN_ID } else { IMAGE_TOKEN_ID };
            for _ in 0..cnt {
                out_ids.push(rep_tok);
                mm_pos_map.push(vi as i32);
                vi += 1;
            }
        } else {
            out_ids.push(tok);
            mm_pos_map.push(-1);
        }
    }
    (
        out_ids,
        Some(VisionInputBatch {
            embeds_bf16: Arc::from(embeds_bf16),
            n_vis_tokens,
            mm_pos_map,
        }),
    )
}

fn has_json_response_format(rf: Option<&Value>) -> bool {
    rf.and_then(Value::as_object)
        .and_then(|m| m.get("type"))
        .and_then(Value::as_str)
        .is_some_and(|t| matches!(t, "json_schema" | "json_object"))
}

fn maybe_append_direct_user_channel(
    prompt: &mut String,
    response_format: Option<&Value>,
    max_new_tokens: usize,
    has_tools: bool,
) {
    if prompt.ends_with("<|start|>assistant")
        && (has_json_response_format(response_format) || (max_new_tokens <= 64 && !has_tools))
    {
        prompt.push_str(" to=user<|message|>");
    }
}

async fn handle_chat_completions(
    socket: &mut TcpStream,
    cfg: &ServerConfig,
    rt: &Arc<LiveRuntime>,
    body: &[u8],
    head: &HttpHead,
) -> Result<()> {
    let t_req = Instant::now();
    let v: Value = serde_json::from_slice(body)?;
    let stream = v.get("stream").and_then(|x| x.as_bool()).unwrap_or(false);
    let msgs = v
        .get("messages")
        .and_then(|x| x.as_array())
        .cloned()
        .unwrap_or_default();
    let tools = v.get("tools").and_then(|x| x.as_array()).cloned();
    let response_format = v.get("response_format").cloned();
    let effort = match parse_reasoning_effort_with_default(&v, cfg.default_reasoning_effort) {
        Ok(e) => e,
        Err(msg) => return write_json(socket, "400 Bad Request", &json!({"error": msg})).await,
    };
    let sampling = parse_sampling_with_defaults(&v, cfg);

    let tok_c = Arc::clone(&rt.tokenizer);
    let rt_c = Arc::clone(rt);
    let tenant_c = head.tenant_id.clone();
    let run_c = head.run_id.clone();
    let zdr = head.zdr || v.get("store").and_then(|x| x.as_bool()) == Some(false);
    let cache_key_c = head.cache_key.clone();
    let cache_ttl = head.cache_ttl_secs;
    let tools_c = tools.clone();
    let max_new_c = sampling.max_new_tokens;
    let prep = tokio::task::spawn_blocking(move || -> Result<PreparedPrompt> {
        let (mut msgs_mm, vis_opt) = extract_and_encode_vision_for_messages(&rt_c, &msgs)?;
        append_response_format_instruction(&mut msgs_mm, response_format.as_ref());
        let mut prompt = render_chat_prompt(&msgs_mm, tools_c.as_deref(), effort, true);
        let has_tools = tools_c.as_deref().is_some_and(|t| !t.is_empty());
        maybe_append_direct_user_channel(
            &mut prompt,
            response_format.as_ref(),
            max_new_c,
            has_tools,
        );
        let raw_ids = TokenChunkCache::encode_cached(&tok_c, &prompt);
        let (ids, vis_batch) = expand_mm_placeholders_and_map(raw_ids, vis_opt);
        if let (Some(ckey), Some(rid)) = (cache_key_c.as_deref(), run_c.as_deref())
            && !zdr
        {
            let rk = RunKey::new(&tenant_c, rid);
            let raw_toks: Vec<u8> = ids.iter().flat_map(|t| t.to_le_bytes()).collect();
            let mut bc = rt_c.blind_cache.lock().unwrap();
            let hit = bc
                .open(rk, 1, ckey)
                .is_some_and(|opened| opened == raw_toks);
            if !hit && !bc.has_entry(rk, 1) {
                let _ = bc.seal(rk, 1, ckey, &raw_toks, cache_ttl);
            }
        }
        let h = (!zdr && vis_batch.is_none())
            .then(|| rolling_tenant_prefix_hashes_64(&tenant_c, &ids, run_c.as_deref()));
        Ok((ids, h, vis_batch))
    })
    .await?;
    let (tokens, hashes, vis_batch) = match prep {
        Ok(t) => t,
        Err(e) => return write_json(socket, "400 Bad Request", &json!({"error": e.to_string()})).await,
    };

    let cancel = Arc::new(AtomicBool::new(false));
    let _guard = CancelGuard(Arc::clone(&cancel));
    let mut rx = rt.worker.submit_generate_full(
        head.tenant_id.clone(),
        head.run_id.clone(),
        tokens.clone(),
        hashes,
        vis_batch,
        head.priority,
        sampling,
        !zdr,
        Arc::clone(&cancel),
    );

    let mut cached_tokens = 0usize;
    let mut restore_ms = 0.0f64;
    let mut ttft_ms = 0.0f64;
    let mut first = true;
    let mut generated_ids = Vec::new();
    let mut finish = "stop";
    let mut dflash_acc = 0u64;
    let mut dflash_rounds = 0u64;

    if stream {
        let mut header_sent = false;
        let id = next_id("chatcmpl");
        let mut splitter = MuseStreamSplitter::new();
        let mut tool_idx = 0usize;
        while let Some(ev) = rx.recv().await {
            match ev {
                WorkerEvent::Start {
                    cached_tokens: ct,
                    restore_ms: rm,
                    ..
                } => {
                    cached_tokens = ct;
                    restore_ms = rm;
                }
                WorkerEvent::Token { token_id, .. } => {
                    if first {
                        ttft_ms = t_req.elapsed().as_secs_f64() * 1000.0;
                        first = false;
                    }
                    if !header_sent {
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\nConnection: close\r\nAccess-Control-Expose-Headers: x-perence-ttft-ms, x-perence-cached-tokens, x-perence-prefix-reused, x-perence-state-restore-ms\r\nx-perence-ttft-ms: {ttft_ms:.2}\r\nx-perence-cached-tokens: {cached_tokens}\r\nx-perence-prefix-reused: {cached_tokens}\r\nx-perence-state-restore-ms: {restore_ms:.2}\r\n\r\n"
                        );
                        socket.write_all(hdr.as_bytes()).await?;
                        header_sent = true;
                    }
                    generated_ids.push(token_id);
                    let piece =
                        String::from_utf8_lossy(rt.tokenizer.decode_token_bytes(token_id))
                            .into_owned();
                    for sd in splitter.push(&piece) {
                        let delta_obj = match sd {
                            StreamDelta::Reasoning(s) => json!({"reasoning_content": s}),
                            StreamDelta::Visible(s) => json!({"content": s}),
                            StreamDelta::ToolCall(tc) => {
                                let idx = tool_idx;
                                tool_idx += 1;
                                let norm_name = normalize_tool_name(&tc.name, tools.as_deref());
                                json!({"tool_calls": [{
                                    "index": idx,
                                    "id": next_id("call"),
                                    "type": "function",
                                    "function": {"name": norm_name, "arguments": tc.arguments.to_string()}
                                }]})
                            }
                        };
                        let chunk = json!({
                            "id": id,
                            "object": "chat.completion.chunk",
                            "model": cfg.model_alias,
                            "choices": [{"index": 0, "delta": delta_obj, "finish_reason": Value::Null}]
                        });
                        if socket
                            .write_all(format!("data: {chunk}\n\n").as_bytes())
                            .await
                            .is_err()
                        {
                            cancel.store(true, Ordering::Relaxed);
                            return Ok(());
                        }
                    }
                }
                WorkerEvent::Done {
                    finish_reason,
                    dflash_accepted_total,
                    dflash_rounds_total,
                    ..
                } => {
                    finish = finish_reason;
                    dflash_acc = dflash_accepted_total;
                    dflash_rounds = dflash_rounds_total;
                    break;
                }
                WorkerEvent::Error(e) => {
                    let err = json!({"error": e});
                    let _ = socket
                        .write_all(format!("data: {err}\n\n").as_bytes())
                        .await;
                    break;
                }
            }
        }
        if header_sent {
            for sd in splitter.finish() {
                let delta_obj = match sd {
                    StreamDelta::Reasoning(s) => json!({"reasoning_content": s}),
                    StreamDelta::Visible(s) => json!({"content": s}),
                    StreamDelta::ToolCall(tc) => {
                        let idx = tool_idx;
                        tool_idx += 1;
                        let norm_name = normalize_tool_name(&tc.name, tools.as_deref());
                        json!({"tool_calls": [{
                            "index": idx,
                            "id": next_id("call"),
                            "type": "function",
                            "function": {"name": norm_name, "arguments": tc.arguments.to_string()}
                        }]})
                    }
                };
                let chunk = json!({
                    "id": id,
                    "object": "chat.completion.chunk",
                    "model": cfg.model_alias,
                    "choices": [{"index": 0, "delta": delta_obj, "finish_reason": Value::Null}]
                });
                let _ = socket.write_all(format!("data: {chunk}\n\n").as_bytes()).await;
            }
            if tool_idx > 0 && finish == "stop" {
                finish = "tool_calls";
            }
            let tail = json!({
                "id": id,
                "object": "chat.completion.chunk",
                "model": cfg.model_alias,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                "usage": {
                    "prompt_tokens": tokens.len(),
                    "completion_tokens": generated_ids.len(),
                    "total_tokens": tokens.len() + generated_ids.len(),
                    "prompt_tokens_details": {"cached_tokens": cached_tokens},
                    "dflash_accepted": dflash_acc,
                    "dflash_rounds": dflash_rounds,
                }
            });
            let _ = socket
                .write_all(format!("data: {tail}\n\ndata: [DONE]\n\n").as_bytes())
                .await;
        }
        return Ok(());
    }

    while let Some(ev) = rx.recv().await {
        match ev {
            WorkerEvent::Start {
                cached_tokens: ct,
                restore_ms: rm,
                ..
            } => {
                cached_tokens = ct;
                restore_ms = rm;
            }
            WorkerEvent::Token { token_id, .. } => {
                if first {
                    ttft_ms = t_req.elapsed().as_secs_f64() * 1000.0;
                    first = false;
                }
                generated_ids.push(token_id);
            }
            WorkerEvent::Done {
                finish_reason,
                dflash_accepted_total,
                dflash_rounds_total,
                ..
            } => {
                finish = finish_reason;
                dflash_acc = dflash_accepted_total;
                dflash_rounds = dflash_rounds_total;
                break;
            }
            WorkerEvent::Error(e) => {
                return write_json(socket, "500 Internal Server Error", &json!({"error": e})).await;
            }
        }
    }
    let raw_text = rt.tokenizer.decode(&generated_ids);
    let (reasoning, visible, tool_calls) = split_muse_stream_output(&raw_text);
    let tc_json: Vec<Value> = tool_calls
        .iter()
        .map(|tc| {
            let norm_name = normalize_tool_name(&tc.name, tools.as_deref());
            json!({
                "id": next_id("call"),
                "type": "function",
                "function": {"name": norm_name, "arguments": tc.arguments.to_string()}
            })
        })
        .collect();
    let mut msg = json!({"role": "assistant", "content": visible});
    if !reasoning.is_empty() {
        msg["reasoning_content"] = json!(reasoning);
    }
    if !tc_json.is_empty() {
        msg["tool_calls"] = json!(tc_json);
        if finish == "stop" {
            finish = "tool_calls";
        }
    }
    let resp_body = json!({
        "id": next_id("chatcmpl"),
        "object": "chat.completion",
        "model": cfg.model_alias,
        "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
        "usage": {
            "prompt_tokens": tokens.len(),
            "completion_tokens": generated_ids.len(),
            "total_tokens": tokens.len() + generated_ids.len(),
            "prompt_tokens_details": {"cached_tokens": cached_tokens},
            "dflash_accepted": dflash_acc,
            "dflash_rounds": dflash_rounds,
        }
    });
    let payload = serde_json::to_vec(&resp_body)?;
    let hdr = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\nAccess-Control-Expose-Headers: x-perence-ttft-ms, x-perence-cached-tokens, x-perence-prefix-reused, x-perence-state-restore-ms\r\nx-perence-ttft-ms: {ttft_ms:.2}\r\nx-perence-cached-tokens: {cached_tokens}\r\nx-perence-prefix-reused: {cached_tokens}\r\nx-perence-state-restore-ms: {restore_ms:.2}\r\n\r\n",
        payload.len()
    );
    socket.write_all(hdr.as_bytes()).await?;
    socket.write_all(&payload).await?;
    Ok(())
}

pub fn normalize_tool_name(name: &str, tools: Option<&[Value]>) -> String {
    let Some(tool_list) = tools else {
        return name.to_string();
    };
    let mut flat_names = Vec::new();
    let mut ns_names = Vec::new();
    let mut full_names = Vec::new();
    for t in tool_list {
        if t.get("type").and_then(|v| v.as_str()) == Some("namespace") {
            let ns = t.get("name").and_then(|v| v.as_str()).unwrap_or("");
            if !ns.is_empty() {
                ns_names.push(ns);
            }
            if let Some(members) = t.get("tools").and_then(|v| v.as_array()) {
                for m in members {
                    let mf = m.get("function").unwrap_or(m);
                    if let Some(mn) = mf.get("name").and_then(|v| v.as_str()) {
                        full_names.push(format!("{ns}.{mn}"));
                    }
                }
            }
        } else {
            let f = t.get("function").unwrap_or(t);
            if let Some(fn_name) = f.get("name").and_then(|v| v.as_str()) {
                flat_names.push(fn_name);
                full_names.push(fn_name.to_string());
            }
        }
    }
    if full_names.iter().any(|f| f == name) {
        return name.to_string();
    }
    if let Some((prefix, suffix)) = name.rsplit_once('.')
        && !suffix.is_empty()
        && !ns_names.contains(&prefix)
        && flat_names.contains(&suffix)
    {
        return suffix.to_string();
    }
    name.to_string()
}

pub struct ResponsesStreamEmitter {
    resp_id: String,
    model_alias: String,
    seq: u64,
    out_index: usize,
    reasoning_id: Option<String>,
    reasoning_idx: usize,
    reasoning_buf: String,
    reasoning_full: String,
    msg_id: Option<String>,
    msg_idx: usize,
    msg_buf: String,
    msg_full: String,
    output: Vec<Value>,
    tc_json: Vec<Value>,
}

pub struct ResponsesFinish {
    pub events: Vec<(String, Value)>,
    pub output: Vec<Value>,
    pub tool_calls_json: Vec<Value>,
    pub reasoning: String,
    pub visible: String,
}

impl ResponsesStreamEmitter {
    pub fn new(resp_id: impl Into<String>, model_alias: impl Into<String>) -> Self {
        Self {
            resp_id: resp_id.into(),
            model_alias: model_alias.into(),
            seq: 0,
            out_index: 0,
            reasoning_id: None,
            reasoning_idx: 0,
            reasoning_buf: String::new(),
            reasoning_full: String::new(),
            msg_id: None,
            msg_idx: 0,
            msg_buf: String::new(),
            msg_full: String::new(),
            output: Vec::new(),
            tc_json: Vec::new(),
        }
    }

    fn next_seq(&mut self) -> u64 {
        let s = self.seq;
        self.seq += 1;
        s
    }

    pub fn created_event(&mut self) -> (String, Value) {
        let s = self.next_seq();
        (
            "response.created".to_string(),
            json!({
                "type": "response.created",
                "sequence_number": s,
                "response": {
                    "id": self.resp_id,
                    "object": "response",
                    "status": "in_progress",
                    "model": self.model_alias,
                    "output": []
                }
            }),
        )
    }

    fn close_reasoning(&mut self, out: &mut Vec<(String, Value)>) {
        if let Some(rid) = self.reasoning_id.take() {
            let text = std::mem::take(&mut self.reasoning_buf);
            let idx = self.reasoning_idx;
            let s1 = self.next_seq();
            out.push((
                "response.reasoning_summary_text.done".to_string(),
                json!({
                    "type": "response.reasoning_summary_text.done",
                    "sequence_number": s1,
                    "item_id": rid,
                    "output_index": idx,
                    "summary_index": 0,
                    "text": text
                }),
            ));
            let s2 = self.next_seq();
            out.push((
                "response.reasoning_summary_part.done".to_string(),
                json!({
                    "type": "response.reasoning_summary_part.done",
                    "sequence_number": s2,
                    "item_id": rid,
                    "output_index": idx,
                    "summary_index": 0,
                    "part": {"type": "summary_text", "text": text}
                }),
            ));
            let item = json!({
                "id": rid,
                "type": "reasoning",
                "status": "completed",
                "summary": [{"type": "summary_text", "text": text}]
            });
            let s3 = self.next_seq();
            out.push((
                "response.output_item.done".to_string(),
                json!({
                    "type": "response.output_item.done",
                    "sequence_number": s3,
                    "output_index": idx,
                    "item": item
                }),
            ));
            self.output.push(item);
        }
    }

    fn close_message(&mut self, out: &mut Vec<(String, Value)>) {
        if let Some(mid) = self.msg_id.take() {
            let text = std::mem::take(&mut self.msg_buf);
            let idx = self.msg_idx;
            let s1 = self.next_seq();
            out.push((
                "response.output_text.done".to_string(),
                json!({
                    "type": "response.output_text.done",
                    "sequence_number": s1,
                    "item_id": mid,
                    "output_index": idx,
                    "content_index": 0,
                    "text": text
                }),
            ));
            let s2 = self.next_seq();
            out.push((
                "response.content_part.done".to_string(),
                json!({
                    "type": "response.content_part.done",
                    "sequence_number": s2,
                    "item_id": mid,
                    "output_index": idx,
                    "content_index": 0,
                    "part": {"type": "output_text", "text": text, "annotations": []}
                }),
            ));
            let item = json!({
                "id": mid,
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}]
            });
            let s3 = self.next_seq();
            out.push((
                "response.output_item.done".to_string(),
                json!({
                    "type": "response.output_item.done",
                    "sequence_number": s3,
                    "output_index": idx,
                    "item": item
                }),
            ));
            self.output.push(item);
        }
    }

    pub fn push_delta(&mut self, sd: StreamDelta, tools: Option<&[Value]>) -> Vec<(String, Value)> {
        let mut out = Vec::new();
        match sd {
            StreamDelta::Reasoning(txt) if !txt.is_empty() => {
                self.close_message(&mut out);
                if self.reasoning_id.is_none() {
                    let rid = next_id("rs");
                    let idx = self.out_index;
                    self.out_index += 1;
                    self.reasoning_idx = idx;
                    let s1 = self.next_seq();
                    out.push((
                        "response.output_item.added".to_string(),
                        json!({
                            "type": "response.output_item.added",
                            "sequence_number": s1,
                            "output_index": idx,
                            "item": {
                                "id": rid,
                                "type": "reasoning",
                                "status": "in_progress",
                                "summary": []
                            }
                        }),
                    ));
                    let s2 = self.next_seq();
                    out.push((
                        "response.reasoning_summary_part.added".to_string(),
                        json!({
                            "type": "response.reasoning_summary_part.added",
                            "sequence_number": s2,
                            "item_id": rid,
                            "output_index": idx,
                            "summary_index": 0,
                            "part": {"type": "summary_text", "text": ""}
                        }),
                    ));
                    self.reasoning_id = Some(rid);
                }
                self.reasoning_buf.push_str(&txt);
                self.reasoning_full.push_str(&txt);
                if let Some(rid) = self.reasoning_id.clone() {
                    let s = self.next_seq();
                    out.push((
                        "response.reasoning_summary_text.delta".to_string(),
                        json!({
                            "type": "response.reasoning_summary_text.delta",
                            "sequence_number": s,
                            "item_id": rid,
                            "output_index": self.reasoning_idx,
                            "summary_index": 0,
                            "delta": txt
                        }),
                    ));
                }
            }
            StreamDelta::Visible(txt) if !txt.is_empty() => {
                self.close_reasoning(&mut out);
                if self.msg_id.is_none() {
                    let mid = next_id("msg");
                    let idx = self.out_index;
                    self.out_index += 1;
                    self.msg_idx = idx;
                    let s1 = self.next_seq();
                    out.push((
                        "response.output_item.added".to_string(),
                        json!({
                            "type": "response.output_item.added",
                            "sequence_number": s1,
                            "output_index": idx,
                            "item": {
                                "id": mid,
                                "type": "message",
                                "role": "assistant",
                                "status": "in_progress",
                                "content": []
                            }
                        }),
                    ));
                    let s2 = self.next_seq();
                    out.push((
                        "response.content_part.added".to_string(),
                        json!({
                            "type": "response.content_part.added",
                            "sequence_number": s2,
                            "item_id": mid,
                            "output_index": idx,
                            "content_index": 0,
                            "part": {"type": "output_text", "text": "", "annotations": []}
                        }),
                    ));
                    self.msg_id = Some(mid);
                }
                self.msg_buf.push_str(&txt);
                self.msg_full.push_str(&txt);
                if let Some(mid) = self.msg_id.clone() {
                    let s = self.next_seq();
                    out.push((
                        "response.output_text.delta".to_string(),
                        json!({
                            "type": "response.output_text.delta",
                            "sequence_number": s,
                            "item_id": mid,
                            "output_index": self.msg_idx,
                            "content_index": 0,
                            "delta": txt
                        }),
                    ));
                }
            }
            StreamDelta::ToolCall(tc) => {
                self.close_reasoning(&mut out);
                self.close_message(&mut out);
                let fc_id = next_id("fc");
                let call_id = next_id("call");
                let idx = self.out_index;
                self.out_index += 1;
                let norm_name = normalize_tool_name(&tc.name, tools);
                let args_s = tc.arguments.to_string();
                let final_args = if args_s.trim().is_empty() {
                    "{}".to_string()
                } else {
                    args_s
                };
                let s1 = self.next_seq();
                out.push((
                    "response.output_item.added".to_string(),
                    json!({
                        "type": "response.output_item.added",
                        "sequence_number": s1,
                        "output_index": idx,
                        "item": {
                            "id": fc_id,
                            "type": "function_call",
                            "call_id": call_id,
                            "name": norm_name,
                            "arguments": "",
                            "status": "in_progress"
                        }
                    }),
                ));
                let s2 = self.next_seq();
                out.push((
                    "response.function_call_arguments.delta".to_string(),
                    json!({
                        "type": "response.function_call_arguments.delta",
                        "sequence_number": s2,
                        "item_id": fc_id,
                        "output_index": idx,
                        "delta": final_args
                    }),
                ));
                let s3 = self.next_seq();
                out.push((
                    "response.function_call_arguments.done".to_string(),
                    json!({
                        "type": "response.function_call_arguments.done",
                        "sequence_number": s3,
                        "item_id": fc_id,
                        "output_index": idx,
                        "arguments": final_args
                    }),
                ));
                let item = json!({
                    "id": fc_id,
                    "type": "function_call",
                    "call_id": call_id,
                    "name": norm_name,
                    "arguments": final_args,
                    "status": "completed"
                });
                let s4 = self.next_seq();
                out.push((
                    "response.output_item.done".to_string(),
                    json!({
                        "type": "response.output_item.done",
                        "sequence_number": s4,
                        "output_index": idx,
                        "item": item
                    }),
                ));
                self.output.push(item);
                self.tc_json.push(json!({
                    "id": call_id,
                    "type": "function",
                    "function": {"name": norm_name, "arguments": final_args}
                }));
            }
            _ => {}
        }
        out
    }

    pub fn completed_event(&mut self, usage: Value) -> (String, Value) {
        let s = self.next_seq();
        (
            "response.completed".to_string(),
            json!({
                "type": "response.completed",
                "sequence_number": s,
                "response": {
                    "id": self.resp_id,
                    "object": "response",
                    "status": "completed",
                    "model": self.model_alias,
                    "output": self.output,
                    "usage": usage,
                }
            }),
        )
    }

    pub fn failed_event(&mut self, err: &str) -> (String, Value) {
        let s = self.next_seq();
        (
            "response.failed".to_string(),
            json!({
                "type": "response.failed",
                "sequence_number": s,
                "response": {
                    "id": self.resp_id,
                    "object": "response",
                    "status": "failed",
                    "model": self.model_alias,
                    "error": {"message": err, "type": "server_error"}
                }
            }),
        )
    }

    pub fn finish(mut self) -> ResponsesFinish {
        let mut out = Vec::new();
        self.close_reasoning(&mut out);
        self.close_message(&mut out);
        self.ensure_non_empty_message(&mut out);
        ResponsesFinish {
            events: out,
            output: self.output,
            tool_calls_json: self.tc_json,
            reasoning: self.reasoning_full,
            visible: self.msg_full,
        }
    }

    pub fn close_and_take_completed(&mut self, usage: Value) -> ResponsesFinish {
        let mut out = Vec::new();
        self.close_reasoning(&mut out);
        self.close_message(&mut out);
        self.ensure_non_empty_message(&mut out);
        out.push(self.completed_event(usage));
        ResponsesFinish {
            events: out,
            output: std::mem::take(&mut self.output),
            tool_calls_json: std::mem::take(&mut self.tc_json),
            reasoning: std::mem::take(&mut self.reasoning_full),
            visible: std::mem::take(&mut self.msg_full),
        }
    }

    fn ensure_non_empty_message(&mut self, out: &mut Vec<(String, Value)>) {
        if self.output.is_empty() {
            let mid = next_id("msg");
            let idx = self.out_index;
            self.out_index += 1;
            let s1 = self.next_seq();
            out.push((
                "response.output_item.added".to_string(),
                json!({
                    "type": "response.output_item.added",
                    "sequence_number": s1,
                    "output_index": idx,
                    "item": {
                        "id": mid,
                        "type": "message",
                        "role": "assistant",
                        "status": "in_progress",
                        "content": []
                    }
                }),
            ));
            let s2 = self.next_seq();
            out.push((
                "response.content_part.added".to_string(),
                json!({
                    "type": "response.content_part.added",
                    "sequence_number": s2,
                    "item_id": mid,
                    "output_index": idx,
                    "content_index": 0,
                    "part": {"type": "output_text", "text": "", "annotations": []}
                }),
            ));
            let s3 = self.next_seq();
            out.push((
                "response.output_text.done".to_string(),
                json!({
                    "type": "response.output_text.done",
                    "sequence_number": s3,
                    "item_id": mid,
                    "output_index": idx,
                    "content_index": 0,
                    "text": ""
                }),
            ));
            let s4 = self.next_seq();
            out.push((
                "response.content_part.done".to_string(),
                json!({
                    "type": "response.content_part.done",
                    "sequence_number": s4,
                    "item_id": mid,
                    "output_index": idx,
                    "content_index": 0,
                    "part": {"type": "output_text", "text": "", "annotations": []}
                }),
            ));
            let item = json!({
                "id": mid,
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "", "annotations": []}]
            });
            let s5 = self.next_seq();
            out.push((
                "response.output_item.done".to_string(),
                json!({
                    "type": "response.output_item.done",
                    "sequence_number": s5,
                    "output_index": idx,
                    "item": item
                }),
            ));
            self.output.push(item);
        }
    }
}

async fn handle_completions(
    socket: &mut TcpStream,
    cfg: &ServerConfig,
    rt: &Arc<LiveRuntime>,
    body: &[u8],
    head: &HttpHead,
) -> Result<()> {
    let t_req = Instant::now();
    let v: Value = serde_json::from_slice(body)?;
    let stream = v.get("stream").and_then(|x| x.as_bool()).unwrap_or(false);
    let prompt = v
        .get("prompt")
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .to_string();
    let sampling = parse_sampling_with_defaults(&v, cfg);
    let tok_c = Arc::clone(&rt.tokenizer);
    let prompt_c = prompt.clone();
    let tokens = tokio::task::spawn_blocking(move || TokenChunkCache::encode_cached(&tok_c, &prompt_c))
        .await?;
    let hashes = (!head.zdr)
        .then(|| rolling_tenant_prefix_hashes_64(&head.tenant_id, &tokens, head.run_id.as_deref()));
    let cancel = Arc::new(AtomicBool::new(false));
    let _guard = CancelGuard(Arc::clone(&cancel));
    let mut rx = rt.worker.submit_generate(
        head.tenant_id.clone(),
        head.run_id.clone(),
        tokens.clone(),
        hashes,
        sampling,
        !head.zdr,
        Arc::clone(&cancel),
    );
    let mut ids = Vec::new();
    let mut ttft_ms = 0.0f64;
    let mut finish = "stop";
    let mut dflash_acc = 0u64;
    let mut dflash_rounds = 0u64;

    if stream {
        let mut header_sent = false;
        let id = next_id("cmpl");
        while let Some(ev) = rx.recv().await {
            match ev {
                WorkerEvent::Start { .. } => {}
                WorkerEvent::Token { token_id, .. } => {
                    if ids.is_empty() {
                        ttft_ms = t_req.elapsed().as_secs_f64() * 1000.0;
                    }
                    if !header_sent {
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\nConnection: close\r\nx-perence-ttft-ms: {ttft_ms:.2}\r\n\r\n"
                        );
                        socket.write_all(hdr.as_bytes()).await?;
                        header_sent = true;
                    }
                    ids.push(token_id);
                    let piece =
                        String::from_utf8_lossy(rt.tokenizer.decode_token_bytes(token_id))
                            .into_owned();
                    let chunk = json!({
                        "id": id,
                        "object": "text_completion",
                        "model": cfg.model_alias,
                        "choices": [{"text": piece, "index": 0, "finish_reason": Value::Null}]
                    });
                    if socket
                        .write_all(format!("data: {chunk}\n\n").as_bytes())
                        .await
                        .is_err()
                    {
                        cancel.store(true, Ordering::Relaxed);
                        return Ok(());
                    }
                }
                WorkerEvent::Done {
                    finish_reason,
                    dflash_accepted_total,
                    dflash_rounds_total,
                    ..
                } => {
                    finish = finish_reason;
                    dflash_acc = dflash_accepted_total;
                    dflash_rounds = dflash_rounds_total;
                    break;
                }
                WorkerEvent::Error(e) => {
                    let err = json!({"error": e});
                    let _ = socket
                        .write_all(format!("data: {err}\n\n").as_bytes())
                        .await;
                    break;
                }
            }
        }
        if header_sent {
            let tail = json!({
                "id": id,
                "object": "text_completion",
                "model": cfg.model_alias,
                "choices": [{"text": "", "index": 0, "finish_reason": finish}],
                "usage": {
                    "prompt_tokens": tokens.len(),
                    "completion_tokens": ids.len(),
                    "total_tokens": tokens.len() + ids.len(),
                    "dflash_accepted": dflash_acc,
                    "dflash_rounds": dflash_rounds,
                }
            });
            let _ = socket
                .write_all(format!("data: {tail}\n\ndata: [DONE]\n\n").as_bytes())
                .await;
        }
        return Ok(());
    }

    while let Some(ev) = rx.recv().await {
        match ev {
            WorkerEvent::Token { token_id, .. } => {
                if ids.is_empty() {
                    ttft_ms = t_req.elapsed().as_secs_f64() * 1000.0;
                }
                ids.push(token_id);
            }
            WorkerEvent::Done {
                finish_reason,
                dflash_accepted_total,
                dflash_rounds_total,
                ..
            } => {
                finish = finish_reason;
                dflash_acc = dflash_accepted_total;
                dflash_rounds = dflash_rounds_total;
                break;
            }
            WorkerEvent::Error(e) => {
                return write_json(socket, "500 Internal Server Error", &json!({"error": e})).await;
            }
            _ => {}
        }
    }
    let text = rt.tokenizer.decode(&ids);
    let body = json!({
        "id": next_id("cmpl"),
        "object": "text_completion",
        "model": cfg.model_alias,
        "choices": [{"text": text, "index": 0, "finish_reason": finish}],
        "usage": {
            "prompt_tokens": tokens.len(),
            "completion_tokens": ids.len(),
            "total_tokens": tokens.len() + ids.len(),
            "dflash_accepted": dflash_acc,
            "dflash_rounds": dflash_rounds,
        },
        "ttft_ms": ttft_ms,
    });
    write_json(socket, "200 OK", &body).await
}

pub fn stable_bpe_word_prefix(raw: &str) -> &str {
    let Some(last_ws) = raw.rfind(char::is_whitespace) else {
        return "";
    };
    let head = &raw[..last_ws];
    let mut end = head.len();
    for (idx, ch) in head.char_indices().rev() {
        if ch.is_whitespace() {
            end = idx;
        } else {
            break;
        }
    }
    &head[..end]
}

pub fn parse_responses_input_to_messages(
    v: &Value,
    base_msgs: Vec<Value>,
) -> Vec<Value> {
    let mut msgs = base_msgs;
    if let Some(ins) = v.get("instructions").and_then(|x| x.as_str())
        && !ins.is_empty()
    {
        if msgs.first().and_then(|m| m.get("role")).and_then(|r| r.as_str()) == Some("system") {
            msgs[0] = json!({"role": "system", "content": ins});
        } else {
            msgs.insert(0, json!({"role": "system", "content": ins}));
        }
    }
    let Some(input_val) = v.get("input") else {
        return msgs;
    };
    if let Some(s) = input_val.as_str() {
        msgs.push(json!({"role": "user", "content": s}));
        return msgs;
    }
    let Some(items) = input_val.as_array() else {
        return msgs;
    };
    let mut pending_reasoning: Option<String> = None;
    let mut pending_content = String::new();
    let mut has_pending_assistant = false;
    let mut pending_calls: Vec<Value> = Vec::new();
    let flush_pending_assistant = |msgs: &mut Vec<Value>,
                                   pending_reasoning: &mut Option<String>,
                                   pending_content: &mut String,
                                   has_pending_assistant: &mut bool,
                                   pending_calls: &mut Vec<Value>| {
        if !*has_pending_assistant && pending_reasoning.is_none() && pending_calls.is_empty() {
            return;
        }
        let mut m = json!({"role": "assistant", "content": std::mem::take(pending_content)});
        if let Some(r) = pending_reasoning.take() {
            m["reasoning_content"] = json!(r);
        }
        if !pending_calls.is_empty() {
            m["tool_calls"] = json!(std::mem::take(pending_calls));
        }
        *has_pending_assistant = false;
        msgs.push(m);
    };
    for item in items {
        let ty = item.get("type").and_then(|x| x.as_str()).unwrap_or("");
        match ty {
            "reasoning" => {
                let mut text = String::new();
                if let Some(sum) = item.get("summary").and_then(|x| x.as_array()) {
                    for s in sum {
                        if let Some(t) = s.get("text").and_then(|x| x.as_str()) {
                            if !text.is_empty() {
                                text.push('\n');
                            }
                            text.push_str(t);
                        }
                    }
                } else if let Some(c) = item.get("content").and_then(|x| x.as_str()) {
                    text.push_str(c);
                }
                if !text.is_empty() {
                    match pending_reasoning.as_mut() {
                        Some(existing) => {
                            existing.push('\n');
                            existing.push_str(&text);
                        }
                        None => pending_reasoning = Some(text),
                    }
                }
            }
            "function_call" => {
                let name = item.get("name").and_then(|x| x.as_str()).unwrap_or("tool");
                let call_id = item
                    .get("call_id")
                    .or_else(|| item.get("id"))
                    .and_then(|x| x.as_str())
                    .unwrap_or("call_0");
                let args = item
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| Value::String("{}".to_string()));
                pending_calls.push(json!({
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": args}
                }));
            }
            "function_call_output" => {
                flush_pending_assistant(
                    &mut msgs,
                    &mut pending_reasoning,
                    &mut pending_content,
                    &mut has_pending_assistant,
                    &mut pending_calls,
                );
                let call_id = item
                    .get("call_id")
                    .and_then(|x| x.as_str())
                    .unwrap_or("tool");
                let out_str = match item.get("output") {
                    Some(Value::String(s)) => s.clone(),
                    Some(other) => other.to_string(),
                    None => String::new(),
                };
                let mut tm = json!({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": out_str,
                });
                if let Some(n) = item.get("name").and_then(|x| x.as_str())
                    && !n.is_empty()
                {
                    tm["name"] = json!(n);
                }
                msgs.push(tm);
            }
            _ => {
                let role_raw = item.get("role").and_then(|x| x.as_str()).unwrap_or("user");
                if role_raw == "assistant" {
                    has_pending_assistant = true;
                    match item.get("content") {
                        Some(Value::String(s)) => pending_content.push_str(s),
                        Some(Value::Array(arr)) => {
                            for part in arr {
                                let pt = part.get("type").and_then(|x| x.as_str()).unwrap_or("");
                                if matches!(pt, "text" | "input_text" | "output_text")
                                    && let Some(t) = part.get("text").and_then(|x| x.as_str())
                                {
                                    pending_content.push_str(t);
                                }
                            }
                        }
                        _ => {}
                    }
                } else {
                    flush_pending_assistant(
                        &mut msgs,
                        &mut pending_reasoning,
                        &mut pending_content,
                        &mut has_pending_assistant,
                        &mut pending_calls,
                    );
                    let role = if role_raw == "developer" {
                        "system"
                    } else {
                        role_raw
                    };
                    let content = item.get("content").cloned().unwrap_or(Value::String(String::new()));
                    msgs.push(json!({"role": role, "content": content}));
                }
            }
        }
    }
    flush_pending_assistant(
        &mut msgs,
        &mut pending_reasoning,
        &mut pending_content,
        &mut has_pending_assistant,
        &mut pending_calls,
    );
    msgs
}

fn build_responses_output_items(
    reasoning: &str,
    visible: &str,
    tool_calls: &[crate::model_config::ParsedToolCall],
) -> (Vec<Value>, Vec<Value>) {
    let mut output = Vec::new();
    let mut tc_json = Vec::new();
    if !reasoning.is_empty() {
        output.push(json!({
            "id": next_id("rs"),
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": reasoning}],
        }));
    }
    if !visible.is_empty() || tool_calls.is_empty() {
        output.push(json!({
            "id": next_id("msg"),
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": visible, "annotations": []}],
        }));
    }
    for tc in tool_calls {
        let cid = next_id("call");
        let args_s = tc.arguments.to_string();
        output.push(json!({
            "id": next_id("fc"),
            "type": "function_call",
            "call_id": cid,
            "name": tc.name,
            "arguments": args_s,
            "status": "completed",
        }));
        tc_json.push(json!({
            "id": cid,
            "type": "function",
            "function": {"name": tc.name, "arguments": args_s}
        }));
    }
    (output, tc_json)
}

async fn write_sse_event(socket: &mut TcpStream, event_name: &str, body: &Value) -> Result<()> {
    let payload = format!("event: {event_name}\ndata: {body}\n\n");
    socket.write_all(payload.as_bytes()).await?;
    Ok(())
}

async fn handle_responses_http(
    socket: &mut TcpStream,
    cfg: &ServerConfig,
    rt: &Arc<LiveRuntime>,
    body: &[u8],
    head: &HttpHead,
) -> Result<()> {
    let t_req = Instant::now();
    let v: Value = serde_json::from_slice(body)?;
    let stream = v.get("stream").and_then(|x| x.as_bool()).unwrap_or(false);
    let prev = v.get("previous_response_id").and_then(|x| x.as_str());
    let base_msgs = if let Some(pid) = prev
        && !head.zdr
    {
        rt.response_history
            .lock()
            .unwrap()
            .get(&head.tenant_id, pid)
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let mut msgs = parse_responses_input_to_messages(&v, base_msgs);
    let tools = v.get("tools").and_then(|x| x.as_array()).cloned();
    let effort = match parse_reasoning_effort_with_default(&v, cfg.default_reasoning_effort) {
        Ok(e) => e,
        Err(msg) => return write_json(socket, "400 Bad Request", &json!({"error": msg})).await,
    };
    let run_id = head.run_id.clone().or_else(|| {
        v.get("prompt_cache_key")
            .and_then(|x| x.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
    });
    let response_format = v
        .get("response_format")
        .or_else(|| v.pointer("/text/format"))
        .cloned();
    let sampling = parse_sampling_with_defaults(&v, cfg);
    let tok_c = Arc::clone(&rt.tokenizer);
    let rt_c = Arc::clone(rt);
    let tenant_c = head.tenant_id.clone();
    let run_c = run_id.clone();
    let zdr = head.zdr;
    let mut msgs_c = msgs.clone();
    append_response_format_instruction(&mut msgs_c, response_format.as_ref());
    let tools_c = tools.clone();
    let max_new_c = sampling.max_new_tokens;
    let prep = tokio::task::spawn_blocking(move || -> Result<PreparedPrompt> {
        let (msgs_mm, vis_opt) = extract_and_encode_vision_for_messages(&rt_c, &msgs_c)?;
        let prompt = render_chat_prompt(&msgs_mm, tools_c.as_deref(), effort, true);
        let mut prompt = prompt;
        let has_tools = tools_c.as_deref().is_some_and(|t| !t.is_empty());
        maybe_append_direct_user_channel(
            &mut prompt,
            response_format.as_ref(),
            max_new_c,
            has_tools,
        );
        let raw_ids = TokenChunkCache::encode_cached(&tok_c, &prompt);
        let (ids, vis_batch) = expand_mm_placeholders_and_map(raw_ids, vis_opt);
        let h = (!zdr && vis_batch.is_none())
            .then(|| rolling_tenant_prefix_hashes_64(&tenant_c, &ids, run_c.as_deref()));
        Ok((ids, h, vis_batch))
    })
    .await?;
    let (tokens, hashes, vis_batch) = match prep {
        Ok(t) => t,
        Err(e) => return write_json(socket, "400 Bad Request", &json!({"error": e.to_string()})).await,
    };

    let cancel = Arc::new(AtomicBool::new(false));
    let _guard = CancelGuard(Arc::clone(&cancel));
    let mut rx = rt.worker.submit_generate_full(
        head.tenant_id.clone(),
        run_id.clone(),
        tokens.clone(),
        hashes,
        vis_batch,
        head.priority,
        sampling,
        !head.zdr,
        Arc::clone(&cancel),
    );
    let rid = next_id("resp");
    let mut cached_tokens = 0usize;
    let mut restore_ms = 0.0f64;
    let mut ttft_ms = 0.0f64;
    let mut first = true;
    let mut ids = Vec::new();
    let mut dflash_acc = 0u64;
    let mut dflash_rounds = 0u64;

    if stream {
        let mut header_sent = false;
        let mut emitter = ResponsesStreamEmitter::new(rid.clone(), cfg.model_alias.clone());
        let mut splitter = MuseStreamSplitter::new();
        while let Some(ev) = rx.recv().await {
            match ev {
                WorkerEvent::Start {
                    cached_tokens: ct,
                    restore_ms: rm,
                    ..
                } => {
                    cached_tokens = ct;
                    restore_ms = rm;
                }
                WorkerEvent::Token { token_id, .. } => {
                    if first {
                        ttft_ms = t_req.elapsed().as_secs_f64() * 1000.0;
                        first = false;
                    }
                    if !header_sent {
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\nConnection: close\r\nAccess-Control-Expose-Headers: x-perence-ttft-ms, x-perence-cached-tokens, x-perence-prefix-reused, x-perence-state-restore-ms\r\nx-perence-ttft-ms: {ttft_ms:.2}\r\nx-perence-cached-tokens: {cached_tokens}\r\nx-perence-prefix-reused: {cached_tokens}\r\nx-perence-state-restore-ms: {restore_ms:.2}\r\n\r\n"
                        );
                        socket.write_all(hdr.as_bytes()).await?;
                        let (ev_name, ev_body) = emitter.created_event();
                        write_sse_event(socket, &ev_name, &ev_body).await?;
                        header_sent = true;
                    }
                    ids.push(token_id);
                    let piece = String::from_utf8_lossy(rt.tokenizer.decode_token_bytes(token_id))
                        .into_owned();
                    for sd in splitter.push(&piece) {
                        for (ev_name, ev_body) in emitter.push_delta(sd, tools.as_deref()) {
                            if write_sse_event(socket, &ev_name, &ev_body).await.is_err() {
                                cancel.store(true, Ordering::Relaxed);
                                return Ok(());
                            }
                        }
                    }
                }
                WorkerEvent::Done {
                    dflash_accepted_total,
                    dflash_rounds_total,
                    ..
                } => {
                    dflash_acc = dflash_accepted_total;
                    dflash_rounds = dflash_rounds_total;
                    break;
                }
                WorkerEvent::Error(e) => {
                    if header_sent {
                        let _ = write_sse_event(
                            socket,
                            "error",
                            &json!({"type": "error", "error": {"message": e, "type": "server_error"}}),
                        )
                        .await;
                        let (fn_name, fn_body) = emitter.failed_event(&e);
                        let _ = write_sse_event(socket, &fn_name, &fn_body).await;
                    } else {
                        return write_json(socket, "500 Internal Server Error", &json!({"error": e}))
                            .await;
                    }
                    return Ok(());
                }
            }
        }
        if !header_sent {
            let hdr = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\nConnection: close\r\nAccess-Control-Expose-Headers: x-perence-ttft-ms, x-perence-cached-tokens, x-perence-prefix-reused, x-perence-state-restore-ms\r\nx-perence-ttft-ms: {ttft_ms:.2}\r\nx-perence-cached-tokens: {cached_tokens}\r\nx-perence-prefix-reused: {cached_tokens}\r\nx-perence-state-restore-ms: {restore_ms:.2}\r\n\r\n"
            );
            socket.write_all(hdr.as_bytes()).await?;
            let (ev_name, ev_body) = emitter.created_event();
            let _ = write_sse_event(socket, &ev_name, &ev_body).await;
        }
        for sd in splitter.finish() {
            for (ev_name, ev_body) in emitter.push_delta(sd, tools.as_deref()) {
                let _ = write_sse_event(socket, &ev_name, &ev_body).await;
            }
        }
        let usage = json!({
            "input_tokens": tokens.len(),
            "output_tokens": ids.len(),
            "total_tokens": tokens.len() + ids.len(),
            "input_tokens_details": {"cached_tokens": cached_tokens},
            "dflash_accepted": dflash_acc,
            "dflash_rounds": dflash_rounds,
        });
        let fin = emitter.close_and_take_completed(usage);
        for (ev_name, ev_body) in fin.events {
            let _ = write_sse_event(socket, &ev_name, &ev_body).await;
        }
        if !head.zdr {
            let mut a_msg = json!({"role": "assistant", "content": fin.visible});
            if !fin.reasoning.is_empty() {
                a_msg["reasoning_content"] = json!(fin.reasoning);
            }
            if !fin.tool_calls_json.is_empty() {
                a_msg["tool_calls"] = json!(fin.tool_calls_json);
            }
            msgs.push(a_msg);
            rt.response_history
                .lock()
                .unwrap()
                .insert(&head.tenant_id, head.run_id.clone(), &rid, msgs);
        }
        return Ok(());
    }

    while let Some(ev) = rx.recv().await {
        match ev {
            WorkerEvent::Start {
                cached_tokens: ct,
                restore_ms: rm,
                ..
            } => {
                cached_tokens = ct;
                restore_ms = rm;
            }
            WorkerEvent::Token { token_id, .. } => {
                if first {
                    ttft_ms = t_req.elapsed().as_secs_f64() * 1000.0;
                    first = false;
                }
                ids.push(token_id);
            }
            WorkerEvent::Done {
                dflash_accepted_total,
                dflash_rounds_total,
                ..
            } => {
                dflash_acc = dflash_accepted_total;
                dflash_rounds = dflash_rounds_total;
                break;
            }
            WorkerEvent::Error(e) => {
                return write_json(socket, "500 Internal Server Error", &json!({"error": e})).await;
            }
        }
    }
    let raw = rt.tokenizer.decode(&ids);
    let (reasoning, visible, mut tool_calls) = split_muse_stream_output(&raw);
    for tc in &mut tool_calls {
        tc.name = normalize_tool_name(&tc.name, tools.as_deref());
    }
    let (output, tc_json) = build_responses_output_items(&reasoning, &visible, &tool_calls);
    if !head.zdr {
        let mut a_msg = json!({"role": "assistant", "content": visible});
        if !reasoning.is_empty() {
            a_msg["reasoning_content"] = json!(reasoning);
        }
        if !tc_json.is_empty() {
            a_msg["tool_calls"] = json!(tc_json);
        }
        msgs.push(a_msg);
        rt.response_history
            .lock()
            .unwrap()
            .insert(&head.tenant_id, head.run_id.clone(), &rid, msgs);
    }
    let resp_body = json!({
        "id": rid,
        "object": "response",
        "status": "completed",
        "model": cfg.model_alias,
        "output": output,
        "usage": {
            "input_tokens": tokens.len(),
            "output_tokens": ids.len(),
            "total_tokens": tokens.len() + ids.len(),
            "input_tokens_details": {"cached_tokens": cached_tokens},
            "dflash_accepted": dflash_acc,
            "dflash_rounds": dflash_rounds,
        },
    });
    let payload = serde_json::to_vec(&resp_body)?;
    let hdr = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\nAccess-Control-Expose-Headers: x-perence-ttft-ms, x-perence-cached-tokens, x-perence-prefix-reused, x-perence-state-restore-ms\r\nx-perence-ttft-ms: {ttft_ms:.2}\r\nx-perence-cached-tokens: {cached_tokens}\r\nx-perence-prefix-reused: {cached_tokens}\r\nx-perence-state-restore-ms: {restore_ms:.2}\r\n\r\n",
        payload.len()
    );
    socket.write_all(hdr.as_bytes()).await?;
    socket.write_all(&payload).await?;
    Ok(())
}

async fn read_ws_text_frame(socket: &mut TcpStream, buf: &mut Vec<u8>) -> Result<Option<String>> {
    let mut tmp = [0u8; 4096];
    loop {
        if buf.len() >= 2 {
            match decode_client_frame(buf) {
                Ok((frame, used)) => {
                    buf.drain(..used);
                    match frame.opcode {
                        WsOpcode::Close => {
                            let _ = socket.write_all(&encode_ws_close_code(1000)).await;
                            return Ok(None);
                        }
                        WsOpcode::Ping => {
                            socket
                                .write_all(&encode_server_frame(WsOpcode::Pong, &frame.payload))
                                .await?;
                        }
                        WsOpcode::Text => {
                            return Ok(Some(String::from_utf8_lossy(&frame.payload).into_owned()));
                        }
                        _ => {}
                    }
                }
                Err(e) if e.to_string().contains("incomplete") => {}
                Err(e) if e.to_string().contains("too large") => {
                    let _ = socket.write_all(&encode_ws_close_code(1009)).await;
                    return Ok(None);
                }
                Err(_) => {
                    let _ = socket.write_all(&encode_ws_close_code(1002)).await;
                    return Ok(None);
                }
            }
        }
        let n = socket.read(&mut tmp).await?;
        if n == 0 {
            return Ok(None);
        }
        buf.extend_from_slice(&tmp[..n]);
    }
}

async fn handle_responses_ws(
    socket: &mut TcpStream,
    cfg: &ServerConfig,
    rt: &Arc<LiveRuntime>,
    tenant_id: &str,
    zdr: bool,
) -> Result<()> {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    let mut active_rx: Option<tokio::sync::mpsc::Receiver<WorkerEvent>> = None;
    let mut active_cancel: Option<CancelGuard> = None;
    let mut active_rid = String::new();
    let mut active_msgs: Vec<Value> = Vec::new();
    let mut active_ids: Vec<u32> = Vec::new();
    let mut active_prompt_len = 0usize;
    let mut active_cached = 0usize;
    let mut active_splitter = MuseStreamSplitter::new();
    let mut active_emitter: Option<ResponsesStreamEmitter> = None;
    let mut active_tools: Option<Vec<Value>> = None;
    let mut local_history: std::collections::HashMap<String, Vec<Value>> =
        std::collections::HashMap::new();

    loop {
        let mut incoming_txt: Option<String> = None;
        if let Some(rx) = active_rx.as_mut() {
            tokio::select! {
                ev_opt = rx.recv() => {
                    match ev_opt {
                        Some(WorkerEvent::Start { cached_tokens, .. }) => {
                            active_cached = cached_tokens;
                        }
                        Some(WorkerEvent::Token { token_id, .. }) => {
                            active_ids.push(token_id);
                            let piece = String::from_utf8_lossy(rt.tokenizer.decode_token_bytes(token_id)).into_owned();
                            if let Some(emitter) = active_emitter.as_mut() {
                                for sd in active_splitter.push(&piece) {
                                    for (_ev_name, ev_body) in emitter.push_delta(sd, active_tools.as_deref()) {
                                        socket.write_all(&encode_server_text_frame(&ev_body.to_string())).await?;
                                    }
                                }
                            }
                        }
                        Some(WorkerEvent::Done { dflash_accepted_total, dflash_rounds_total, .. }) => {
                            if let Some(mut emitter) = active_emitter.take() {
                                for sd in active_splitter.finish() {
                                    for (_ev_name, ev_body) in emitter.push_delta(sd, active_tools.as_deref()) {
                                        socket.write_all(&encode_server_text_frame(&ev_body.to_string())).await?;
                                    }
                                }
                                let usage = json!({
                                    "input_tokens": active_prompt_len,
                                    "output_tokens": active_ids.len(),
                                    "total_tokens": active_prompt_len + active_ids.len(),
                                    "input_tokens_details": {"cached_tokens": active_cached},
                                    "dflash_accepted": dflash_accepted_total,
                                    "dflash_rounds": dflash_rounds_total,
                                });
                                let fin = emitter.close_and_take_completed(usage);
                                if !zdr {
                                    let mut a_msg = json!({"role": "assistant", "content": fin.visible});
                                    if !fin.reasoning.is_empty() {
                                        a_msg["reasoning_content"] = json!(fin.reasoning);
                                    }
                                    if !fin.tool_calls_json.is_empty() {
                                        a_msg["tool_calls"] = json!(fin.tool_calls_json);
                                    }
                                    let mut updated = std::mem::take(&mut active_msgs);
                                    updated.push(a_msg);
                                    rt.response_history.lock().unwrap().insert(tenant_id, None, &active_rid, updated.clone());
                                    local_history.insert(active_rid.clone(), updated);
                                }
                                for (_ev_name, ev_body) in fin.events {
                                    socket.write_all(&encode_server_text_frame(&ev_body.to_string())).await?;
                                }
                            }
                            active_rx = None;
                            drop(active_cancel.take());
                            active_tools = None;
                            active_ids.clear();
                        }
                        Some(WorkerEvent::Error(err)) => {
                            if let Some(mut emitter) = active_emitter.take() {
                                let (_, ev_body) = emitter.failed_event(&err);
                                let _ = socket.write_all(&encode_server_text_frame(&ev_body.to_string())).await;
                            } else {
                                let _ = socket.write_all(&encode_server_text_frame(
                                    &json!({"type": "error", "error": {"message": err, "type": "server_error"}}).to_string(),
                                )).await;
                            }
                            active_rx = None;
                            drop(active_cancel.take());
                            active_tools = None;
                            active_ids.clear();
                        }
                        None => {
                            if let Some(mut emitter) = active_emitter.take() {
                                let (_, ev_body) = emitter.failed_event("worker_error");
                                let _ = socket.write_all(&encode_server_text_frame(&ev_body.to_string())).await;
                            } else {
                                let _ = socket.write_all(&encode_server_text_frame(
                                    &json!({"type": "error", "error": "worker_error"}).to_string(),
                                )).await;
                            }
                            active_rx = None;
                            drop(active_cancel.take());
                            active_tools = None;
                            active_ids.clear();
                        }
                    }
                    continue;
                }
                rd = socket.read(&mut tmp) => {
                    let n = rd?;
                    if n == 0 {
                        drop(active_cancel.take());
                        return Ok(());
                    }
                    buf.extend_from_slice(&tmp[..n]);
                    if buf.len() >= 2
                        && let Ok((frame, used)) = decode_client_frame(&buf)
                    {
                        buf.drain(..used);
                        match frame.opcode {
                            WsOpcode::Close => {
                                drop(active_cancel.take());
                                let _ = socket.write_all(&encode_ws_close_code(1000)).await;
                                return Ok(());
                            }
                            WsOpcode::Ping => {
                                socket.write_all(&encode_server_frame(WsOpcode::Pong, &frame.payload)).await?;
                            }
                            WsOpcode::Text => {
                                incoming_txt = Some(String::from_utf8_lossy(&frame.payload).into_owned());
                            }
                            _ => {}
                        }
                    }
                }
            }
        } else {
            let Some(t) = read_ws_text_frame(socket, &mut buf).await? else {
                return Ok(());
            };
            incoming_txt = Some(t);
        }

        let Some(txt) = incoming_txt else {
            continue;
        };
        let Ok(v) = serde_json::from_str::<Value>(&txt) else {
            continue;
        };
        let ev = v.get("type").and_then(|x| x.as_str()).unwrap_or("");
        if ev == "response.cancel" {
            drop(active_cancel.take());
            active_rx = None;
            active_ids.clear();
            active_msgs.clear();
            socket
                .write_all(&encode_server_text_frame(
                    &json!({"type": "response.cancelled"}).to_string(),
                ))
                .await?;
            continue;
        }
        if ev != "response.create" {
            continue;
        }
        drop(active_cancel.take());
        let rid = next_id("resp");
        let req = v.get("response").unwrap_or(&v);
        let prev = req.get("previous_response_id").and_then(|x| x.as_str());
        let base_msgs = if let Some(pid) = prev
            && !zdr
        {
            local_history
                .get(pid)
                .cloned()
                .or_else(|| rt.response_history.lock().unwrap().get(tenant_id, pid))
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let msgs = parse_responses_input_to_messages(req, base_msgs);
        let tools = req.get("tools").and_then(|x| x.as_array()).cloned();
        let effort = match parse_reasoning_effort_with_default(req, cfg.default_reasoning_effort) {
            Ok(e) => e,
            Err(msg) => {
                socket
                    .write_all(&encode_server_text_frame(
                        &json!({"type": "error", "error": msg}).to_string(),
                    ))
                    .await?;
                continue;
            }
        };
        let run_id = req
            .get("prompt_cache_key")
            .and_then(|x| x.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string());
        let response_format = req
            .get("response_format")
            .or_else(|| req.pointer("/text/format"))
            .cloned();
        let sampling = parse_sampling_with_defaults(req, cfg);
        let tok_c = Arc::clone(&rt.tokenizer);
        let mut msgs_c = msgs.clone();
        append_response_format_instruction(&mut msgs_c, response_format.as_ref());
        let tools_c = tools.clone();
        let max_new_c = sampling.max_new_tokens;
        let tenant_c = tenant_id.to_string();
        let run_c = run_id.clone();
        let (tokens, hashes) = tokio::task::spawn_blocking(move || {
            let mut prompt = render_chat_prompt(&msgs_c, tools_c.as_deref(), effort, true);
            let has_tools = tools_c.as_deref().is_some_and(|t| !t.is_empty());
            maybe_append_direct_user_channel(
                &mut prompt,
                response_format.as_ref(),
                max_new_c,
                has_tools,
            );
            let ids = TokenChunkCache::encode_cached(&tok_c, &prompt);
            let h = (!zdr).then(|| rolling_tenant_prefix_hashes_64(&tenant_c, &ids, run_c.as_deref()));
            (ids, h)
        })
        .await?;
        let cancel = Arc::new(AtomicBool::new(false));
        let rx = rt.worker.submit_generate(
            tenant_id.to_string(),
            run_id,
            tokens.clone(),
            hashes,
            sampling,
            !zdr,
            Arc::clone(&cancel),
        );
        active_rid = rid.clone();
        active_msgs = msgs;
        active_tools = tools;
        active_prompt_len = tokens.len();
        active_cached = 0;
        active_cancel = Some(CancelGuard(cancel));
        active_rx = Some(rx);
        active_ids.clear();
        active_splitter = MuseStreamSplitter::new();
        let mut emitter = ResponsesStreamEmitter::new(rid, cfg.model_alias.clone());
        let (_ev_name, ev_body) = emitter.created_event();
        active_emitter = Some(emitter);
        socket
            .write_all(&encode_server_text_frame(&ev_body.to_string()))
            .await?;
    }
}

async fn handle_realtime_ws(
    socket: &mut TcpStream,
    cfg: &ServerConfig,
    rt: &Arc<LiveRuntime>,
    tenant_id: &str,
    zdr: bool,
) -> Result<()> {
    socket
        .write_all(&encode_server_text_frame(
            &json!({
                "type": "session.created",
                "session": {"id": next_id("sess"), "model": cfg.model_alias, "max_seq_len": cfg.context_preset.tokens()},
                "capabilities": ["live_typing", "incremental_prefill", "cancel"]
            })
            .to_string(),
        ))
        .await?;

    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    let mut instructions = String::new();
    let mut staged_msgs: Vec<Value> = Vec::new();
    let mut staged_tools: Option<Vec<Value>> = None;
    let mut staged_response_format: Option<Value> = None;
    let mut staged_temperature: Option<f32> = None;
    let mut staged_max_output_tokens: Option<usize> = None;
    let mut effort = cfg.default_reasoning_effort;
    let mut live_typing = true;
    let mut draft_text = String::new();
    let mut prefetched_tokens = 0usize;
    let mut active_rx: Option<tokio::sync::mpsc::Receiver<WorkerEvent>> = None;
    let mut active_cancel: Option<CancelGuard> = None;
    let mut active_rid = String::new();
    let mut active_user_text: Option<String> = None;
    let mut active_ids: Vec<u32> = Vec::new();
    let mut active_splitter = MuseStreamSplitter::new();

    loop {
        let mut incoming_txt: Option<String> = None;
        if let Some(rx) = active_rx.as_mut() {
            tokio::select! {
                ev_opt = rx.recv() => {
                    match ev_opt {
                        Some(WorkerEvent::Token { token_id, .. }) => {
                            active_ids.push(token_id);
                            let piece = String::from_utf8_lossy(rt.tokenizer.decode_token_bytes(token_id)).into_owned();
                            for sd in active_splitter.push(&piece) {
                                let payload = match sd {
                                    StreamDelta::Reasoning(s) => json!({"type": "response.reasoning_text.delta", "delta": s}),
                                    StreamDelta::Visible(s) => json!({"type": "response.output_text.delta", "delta": s}),
                                    StreamDelta::ToolCall(_) => continue,
                                };
                                socket.write_all(&encode_server_text_frame(&payload.to_string())).await?;
                            }
                        }
                        Some(WorkerEvent::Done { .. }) => {
                            for sd in active_splitter.finish() {
                                let payload = match sd {
                                    StreamDelta::Reasoning(s) => json!({"type": "response.reasoning_text.delta", "delta": s}),
                                    StreamDelta::Visible(s) => json!({"type": "response.output_text.delta", "delta": s}),
                                    StreamDelta::ToolCall(_) => continue,
                                };
                                socket.write_all(&encode_server_text_frame(&payload.to_string())).await?;
                            }
                            let raw = rt.tokenizer.decode(&active_ids);
                            let (reasoning, visible, tool_calls) = split_muse_stream_output(&raw);
                            let (_, tc_json) = build_responses_output_items(&reasoning, &visible, &tool_calls);
                            if let Some(ut) = active_user_text.take() {
                                staged_msgs.push(json!({"role": "user", "content": ut}));
                            }
                            let mut a_msg = json!({"role": "assistant", "content": visible});
                            if !reasoning.is_empty() {
                                a_msg["reasoning_content"] = json!(reasoning);
                            }
                            if !tc_json.is_empty() {
                                a_msg["tool_calls"] = json!(tc_json);
                            }
                            staged_msgs.push(a_msg);
                            socket.write_all(&encode_server_text_frame(
                                &json!({"type": "response.done", "response": {"id": active_rid, "status": "completed", "reasoning": reasoning, "output_text": visible}}).to_string(),
                            )).await?;
                            active_rx = None;
                            drop(active_cancel.take());
                            active_ids.clear();
                        }
                        Some(WorkerEvent::Error(e)) => {
                            let _ = socket.write_all(&encode_server_text_frame(
                                &json!({"type": "error", "error": e}).to_string(),
                            )).await;
                            active_rx = None;
                            drop(active_cancel.take());
                            active_ids.clear();
                        }
                        None => {
                            active_rx = None;
                            drop(active_cancel.take());
                            active_ids.clear();
                        }
                        _ => {}
                    }
                    continue;
                }
                rd = socket.read(&mut tmp) => {
                    let n = rd?;
                    if n == 0 {
                        drop(active_cancel.take());
                        return Ok(());
                    }
                    buf.extend_from_slice(&tmp[..n]);
                    if buf.len() >= 2
                        && let Ok((frame, used)) = decode_client_frame(&buf)
                    {
                        buf.drain(..used);
                        match frame.opcode {
                            WsOpcode::Close => {
                                drop(active_cancel.take());
                                let _ = socket.write_all(&encode_ws_close_code(1000)).await;
                                return Ok(());
                            }
                            WsOpcode::Ping => {
                                socket.write_all(&encode_server_frame(WsOpcode::Pong, &frame.payload)).await?;
                            }
                            WsOpcode::Text => {
                                incoming_txt = Some(String::from_utf8_lossy(&frame.payload).into_owned());
                            }
                            _ => {}
                        }
                    }
                }
            }
        } else {
            let Some(t) = read_ws_text_frame(socket, &mut buf).await? else {
                return Ok(());
            };
            incoming_txt = Some(t);
        }

        let Some(txt) = incoming_txt else {
            continue;
        };
        let Ok(v) = serde_json::from_str::<Value>(&txt) else {
            continue;
        };
        let ev = v.get("type").and_then(|x| x.as_str()).unwrap_or("");
        match ev {
            "session.update" => {
                if let Some(s) = v.get("session") {
                    if let Some(ins) = s.get("instructions").and_then(|x| x.as_str()) {
                        instructions = ins.to_string();
                    }
                    if let Some(m) = s.get("messages").and_then(|x| x.as_array()) {
                        staged_msgs = m.clone();
                    }
                    if let Some(t) = s.get("tools").and_then(|x| x.as_array()) {
                        staged_tools = Some(t.clone());
                    }
                    if let Some(rf) = s.get("response_format").or_else(|| s.pointer("/text/format")) {
                        staged_response_format = if rf.is_null() { None } else { Some(rf.clone()) };
                    }
                    if let Some(temp) = s.get("temperature").and_then(|x| x.as_f64()) {
                        staged_temperature = Some((temp as f32).max(0.0));
                    }
                    if let Some(mt) = s
                        .get("max_output_tokens")
                        .or_else(|| s.get("max_completion_tokens"))
                        .or_else(|| s.get("max_tokens"))
                        .and_then(|x| x.as_u64())
                    {
                        staged_max_output_tokens = Some((mt as usize).clamp(1, 32_768));
                    }
                    if let Some(ef) = s.get("reasoning_effort").and_then(|x| x.as_str()) {
                        match ReasoningEffort::parse(ef) {
                            Some(e) => effort = e,
                            None => {
                                socket
                                    .write_all(&encode_server_text_frame(
                                        &json!({"type": "error", "error": format!("invalid reasoning_effort '{ef}': expected one of low, medium, high, xhigh")}).to_string(),
                                    ))
                                    .await?;
                                continue;
                            }
                        }
                    }
                    if let Some(lt) = s.pointer("/live_typing/enabled").and_then(|x| x.as_bool()) {
                        live_typing = lt;
                    }
                }
                socket
                    .write_all(&encode_server_text_frame(
                        &json!({"type": "session.updated"}).to_string(),
                    ))
                    .await?;
            }
            "prefix.warm" | "cache.warm" => {
                if zdr {
                    socket
                        .write_all(&encode_server_text_frame(
                            &json!({"type": "prefix.warmed", "status": "skipped_zdr"}).to_string(),
                        ))
                        .await?;
                } else {
                    let mut msgs = staged_msgs.clone();
                    if !instructions.is_empty() {
                        msgs.insert(0, json!({"role": "system", "content": instructions}));
                    }
                    let prompt = render_chat_prompt(&msgs, staged_tools.as_deref(), effort, false);
                    let tok_c = Arc::clone(&rt.tokenizer);
                    let toks = tokio::task::spawn_blocking(move || TokenChunkCache::encode_cached(&tok_c, &prompt)).await?;
                    let rx = rt.worker.warm_prefix(tenant_id.to_string(), None, toks, None);
                    if let Ok(out) = rx.await {
                        prefetched_tokens = out.cached_tokens + out.prefilled_tokens;
                        socket
                            .write_all(&encode_server_text_frame(
                                &json!({"type": "prefix.warmed", "status": out.status, "cached_tokens": out.cached_tokens, "prefilled_tokens": out.prefilled_tokens, "prefill_ms": out.prefill_ms}).to_string(),
                            ))
                            .await?;
                    }
                }
            }
            "input_buffer.append" | "input_text_buffer.append" => {
                if let Some(d) = v.get("delta").and_then(|x| x.as_str()) {
                    draft_text.push_str(d);
                }
                if live_typing && !zdr {
                    let stable = draft_text
                        .rfind(char::is_whitespace)
                        .map(|i| &draft_text[..=i])
                        .unwrap_or("");
                    if !stable.is_empty() {
                        let mut msgs = staged_msgs.clone();
                        msgs.push(json!({"role": "user", "content": stable}));
                        let prompt =
                            render_chat_prompt(&msgs, staged_tools.as_deref(), effort, false);
                        let tok_c = Arc::clone(&rt.tokenizer);
                        let toks = tokio::task::spawn_blocking(move || TokenChunkCache::encode_cached(&tok_c, &prompt)).await?;
                        let hashes = rolling_tenant_prefix_hashes_64(tenant_id, &toks, None);
                        let aligned = (toks.len() / 64) * 64;
                        if aligned > prefetched_tokens {
                            drop(rt.worker.warm_prefix(tenant_id.to_string(), None, toks, Some(hashes)));
                            prefetched_tokens = aligned;
                        }
                    }
                }
            }
            "input_buffer.set" | "input_text_buffer.set" => {
                if let Some(t) = v.get("text").and_then(|x| x.as_str()) {
                    draft_text = t.to_string();
                }
            }
            "input_buffer.clear" | "input_text_buffer.clear" => {
                let discarded = prefetched_tokens;
                draft_text.clear();
                prefetched_tokens = 0;
                socket
                    .write_all(&encode_server_text_frame(
                        &json!({"type": "input_buffer.cleared", "discarded_prefill_tokens": discarded}).to_string(),
                    ))
                    .await?;
            }
            "input_buffer.commit" | "input_text_buffer.commit" => {
                if let Some(t) = v.get("text").and_then(|x| x.as_str()) {
                    draft_text = t.to_string();
                }
                let mut msgs = staged_msgs.clone();
                if !instructions.is_empty()
                    && msgs.first().and_then(|m| m.get("role")).and_then(|r| r.as_str())
                        != Some("system")
                {
                    msgs.insert(0, json!({"role": "system", "content": instructions}));
                }
                msgs.push(json!({"role": "user", "content": draft_text}));
                let prompt = render_chat_prompt(&msgs, staged_tools.as_deref(), effort, true);
                let tok_c = Arc::clone(&rt.tokenizer);
                let toks = tokio::task::spawn_blocking(move || TokenChunkCache::encode_cached(&tok_c, &prompt)).await?;
                let wasted = prefetched_tokens.saturating_sub(toks.len());
                socket
                    .write_all(&encode_server_text_frame(
                        &json!({"type": "input_buffer.committed", "tokens": toks.len(), "wasted_prefill_tokens": wasted}).to_string(),
                    ))
                    .await?;
            }
            "conversation.item.create" => {
                if let Some(item) = v.get("item") {
                    let role = item.get("role").and_then(|x| x.as_str()).unwrap_or("user");
                    let content = item.get("content").cloned().unwrap_or(Value::String(String::new()));
                    staged_msgs.push(json!({"role": role, "content": content}));
                    socket
                        .write_all(&encode_server_text_frame(
                            &json!({"type": "conversation.item.created", "item": item}).to_string(),
                        ))
                        .await?;
                }
            }
            "response.create" => {
                drop(active_cancel.take());
                let req = v.get("response").unwrap_or(&v);
                let rid = next_id("resp");
                let mut msgs = staged_msgs.clone();
                if !instructions.is_empty()
                    && msgs.first().and_then(|m| m.get("role")).and_then(|r| r.as_str())
                        != Some("system")
                {
                    msgs.insert(0, json!({"role": "system", "content": instructions}));
                }
                let committed_user = (!draft_text.is_empty()).then(|| draft_text.clone());
                if let Some(ref ut) = committed_user {
                    msgs.push(json!({"role": "user", "content": ut}));
                }
                draft_text.clear();
                prefetched_tokens = 0;

                let eff = match parse_reasoning_effort_with_default(req, effort) {
                    Ok(e) => e,
                    Err(msg) => {
                        socket
                            .write_all(&encode_server_text_frame(
                                &json!({"type": "error", "error": msg}).to_string(),
                            ))
                            .await?;
                        continue;
                    }
                };
                let eff_rf = req
                    .get("response_format")
                    .or_else(|| req.pointer("/text/format"))
                    .cloned()
                    .or_else(|| staged_response_format.clone());
                let mut sampling = parse_sampling_with_defaults(req, cfg);
                if req.get("temperature").is_none()
                    && let Some(t) = staged_temperature
                {
                    sampling.temperature = t;
                }
                if req.get("max_output_tokens").is_none()
                    && req.get("max_completion_tokens").is_none()
                    && req.get("max_tokens").is_none()
                    && let Some(mt) = staged_max_output_tokens
                {
                    sampling.max_new_tokens = mt;
                }
                append_response_format_instruction(&mut msgs, eff_rf.as_ref());
                let mut prompt = render_chat_prompt(&msgs, staged_tools.as_deref(), eff, true);
                let has_tools = staged_tools.as_deref().is_some_and(|t| !t.is_empty());
                maybe_append_direct_user_channel(
                    &mut prompt,
                    eff_rf.as_ref(),
                    sampling.max_new_tokens,
                    has_tools,
                );
                let tok_c = Arc::clone(&rt.tokenizer);
                let tenant_c = tenant_id.to_string();
                let (toks, hashes) = tokio::task::spawn_blocking(move || {
                    let ids = TokenChunkCache::encode_cached(&tok_c, &prompt);
                    let h = (!zdr).then(|| rolling_tenant_prefix_hashes_64(&tenant_c, &ids, None));
                    (ids, h)
                })
                .await?;
                let cancel = Arc::new(AtomicBool::new(false));
                let rx = rt.worker.submit_generate(
                    tenant_id.to_string(),
                    None,
                    toks,
                    hashes,
                    sampling,
                    !zdr,
                    Arc::clone(&cancel),
                );
                active_rid = rid.clone();
                active_user_text = committed_user;
                active_cancel = Some(CancelGuard(cancel));
                active_rx = Some(rx);
                active_ids.clear();
                active_splitter = MuseStreamSplitter::new();
                socket
                    .write_all(&encode_server_text_frame(
                        &json!({"type": "response.created", "response": {"id": rid}}).to_string(),
                    ))
                    .await?;
            }
            "response.cancel" => {
                drop(active_cancel.take());
                active_rx = None;
                active_ids.clear();
                socket
                    .write_all(&encode_server_text_frame(
                        &json!({"type": "response.cancelled"}).to_string(),
                    ))
                    .await?;
            }
            _ => {}
        }
    }
}

async fn handle_opencode_ws(
    socket: &mut TcpStream,
    cfg: &ServerConfig,
    rt: &Arc<LiveRuntime>,
    tenant_id: &str,
    zdr: bool,
) -> Result<()> {
    socket
        .write_all(&encode_server_text_frame(
            &json!({
                "type": "ready",
                "model": cfg.model_alias,
                "max_seq_len": cfg.context_preset.tokens(),
                "protocol": "perence-ws-prefill-v1"
            })
            .to_string(),
        ))
        .await?;

    let mut buf = Vec::new();
    let mut staged_msgs: Vec<Value> = Vec::new();
    let mut staged_tools: Option<Vec<Value>> = None;
    let mut effort = cfg.default_reasoning_effort;
    let mut session_id: Option<String> = None;
    let mut last_draft = String::new();
    let mut last_stable_tokens = 0usize;

    while let Some(txt) = read_ws_text_frame(socket, &mut buf).await? {
        let Ok(v) = serde_json::from_str::<Value>(&txt) else {
            continue;
        };
        let ty = v.get("type").and_then(|x| x.as_str()).unwrap_or("");
        if let Some(sid) = v.get("session_id").and_then(|x| x.as_str())
            && !sid.is_empty()
        {
            session_id = Some(sid.to_string());
        }
        match ty {
            "ping" => {
                socket
                    .write_all(&encode_server_text_frame(&json!({"type": "pong"}).to_string()))
                    .await?;
            }
            "reset" => {
                staged_msgs.clear();
                staged_tools = None;
                last_draft.clear();
                last_stable_tokens = 0;
                socket
                    .write_all(&encode_server_text_frame(
                        &json!({"type": "reset_ack", "session_id": session_id}).to_string(),
                    ))
                    .await?;
            }
            "cancel" => {
                socket
                    .write_all(&encode_server_text_frame(
                        &json!({"type": "cancelled", "session_id": session_id}).to_string(),
                    ))
                    .await?;
            }
            "system" => {
                if let Some(m) = v.get("messages").and_then(|x| x.as_array()) {
                    staged_msgs = m.clone();
                }
                if let Some(t) = v.get("tools").and_then(|x| x.as_array()) {
                    staged_tools = Some(t.clone());
                }
                if let Some(ef) = v.get("reasoning_effort").and_then(|x| x.as_str()) {
                    match ReasoningEffort::parse(ef) {
                        Some(e) => effort = e,
                        None => {
                            socket
                                .write_all(&encode_server_text_frame(
                                    &json!({"type": "error", "message": format!("invalid reasoning_effort '{ef}': expected one of low, medium, high, xhigh")}).to_string(),
                                ))
                                .await?;
                            continue;
                        }
                    }
                }
                last_draft.clear();
                last_stable_tokens = 0;
                if zdr {
                    socket
                        .write_all(&encode_server_text_frame(
                            &json!({
                                "type": "prefill_ack",
                                "stage": "system",
                                "session_id": session_id,
                                "total_tokens": 0,
                                "reused_tokens": 0,
                                "prefilled_tokens": 0,
                                "cached_snapshot": false,
                                "used_live_vram": false,
                                "prefill_ms": 0.0,
                                "restore_ms": 0.0,
                                "cache_tier": "zdr_off"
                            })
                            .to_string(),
                        ))
                        .await?;
                } else {
                    let prompt =
                        render_chat_prompt(&staged_msgs, staged_tools.as_deref(), effort, false);
                    let tok_c = Arc::clone(&rt.tokenizer);
                    let toks = tokio::task::spawn_blocking(move || TokenChunkCache::encode_cached(&tok_c, &prompt)).await?;
                    let total_tokens = toks.len();
                    let hashes =
                        rolling_tenant_prefix_hashes_64(tenant_id, &toks, session_id.as_deref());
                    let rx = rt
                        .worker
                        .warm_prefix(tenant_id.to_string(), session_id.clone(), toks, Some(hashes));
                    if let Ok(out) = rx.await {
                        last_stable_tokens = out.cached_tokens + out.prefilled_tokens;
                        socket
                            .write_all(&encode_server_text_frame(
                                &json!({
                                    "type": "prefill_ack",
                                    "stage": "system",
                                    "session_id": session_id,
                                    "total_tokens": total_tokens,
                                    "reused_tokens": out.cached_tokens,
                                    "prefilled_tokens": out.prefilled_tokens,
                                    "cached_snapshot": out.cached_tokens > 0 || out.prefilled_tokens > 0,
                                    "used_live_vram": true,
                                    "prefill_ms": out.prefill_ms,
                                    "restore_ms": out.restore_ms,
                                    "cache_tier": if out.cached_tokens > 0 { "hit" } else { "warmed" }
                                })
                                .to_string(),
                            ))
                            .await?;
                    }
                }
            }
            "draft" => {
                let text = v.get("text").and_then(|x| x.as_str()).unwrap_or("");
                let min_delta = v
                    .get("min_delta_tokens")
                    .and_then(|x| x.as_u64())
                    .unwrap_or(4) as usize;
                last_draft = text.to_string();
                let stable = stable_bpe_word_prefix(text);
                if zdr || stable.is_empty() {
                    socket
                        .write_all(&encode_server_text_frame(
                            &json!({
                                "type": "skipped",
                                "stage": "draft",
                                "session_id": session_id,
                                "reason": if zdr { "zdr" } else { "no_stable_boundary" },
                                "stable_tokens": last_stable_tokens,
                                "already_prefilled_tokens": last_stable_tokens
                            })
                            .to_string(),
                        ))
                        .await?;
                    continue;
                }
                let mut msgs = staged_msgs.clone();
                msgs.push(json!({"role": "user", "content": stable}));
                let prompt = render_chat_prompt(&msgs, staged_tools.as_deref(), effort, false);
                let tok_c = Arc::clone(&rt.tokenizer);
                let toks = tokio::task::spawn_blocking(move || TokenChunkCache::encode_cached(&tok_c, &prompt)).await?;
                let total_tokens = toks.len();
                let aligned = (total_tokens / 64) * 64;
                if aligned < last_stable_tokens + min_delta {
                    socket
                        .write_all(&encode_server_text_frame(
                            &json!({
                                "type": "skipped",
                                "stage": "draft",
                                "session_id": session_id,
                                "reason": "below_delta_threshold",
                                "stable_tokens": aligned,
                                "already_prefilled_tokens": last_stable_tokens
                            })
                            .to_string(),
                        ))
                        .await?;
                    continue;
                }
                let hashes =
                    rolling_tenant_prefix_hashes_64(tenant_id, &toks, session_id.as_deref());
                let rx = rt
                    .worker
                    .warm_prefix(tenant_id.to_string(), session_id.clone(), toks, Some(hashes));
                if let Ok(out) = rx.await {
                    last_stable_tokens = out.cached_tokens + out.prefilled_tokens;
                    socket
                        .write_all(&encode_server_text_frame(
                            &json!({
                                "type": "prefill_ack",
                                "stage": "draft",
                                "session_id": session_id,
                                "total_tokens": total_tokens,
                                "reused_tokens": out.cached_tokens,
                                "prefilled_tokens": out.prefilled_tokens,
                                "cached_snapshot": out.cached_tokens > 0 || out.prefilled_tokens > 0,
                                "used_live_vram": true,
                                "prefill_ms": out.prefill_ms,
                                "restore_ms": out.restore_ms,
                                "cache_tier": if out.cached_tokens > 0 { "hit" } else { "warmed" }
                            })
                            .to_string(),
                        ))
                        .await?;
                }
            }
            "commit" => {
                let t_req = Instant::now();
                let text = v
                    .get("text")
                    .and_then(|x| x.as_str())
                    .unwrap_or(&last_draft)
                    .to_string();
                let mut msgs = staged_msgs.clone();
                if !text.is_empty() {
                    msgs.push(json!({"role": "user", "content": text}));
                }
                last_draft.clear();
                let eff = match parse_reasoning_effort_with_default(&v, effort) {
                    Ok(e) => e,
                    Err(msg) => {
                        socket
                            .write_all(&encode_server_text_frame(
                                &json!({"type": "error", "message": msg}).to_string(),
                            ))
                            .await?;
                        continue;
                    }
                };
                let prompt = render_chat_prompt(&msgs, staged_tools.as_deref(), eff, true);
                let tok_c = Arc::clone(&rt.tokenizer);
                let toks = tokio::task::spawn_blocking(move || TokenChunkCache::encode_cached(&tok_c, &prompt)).await?;
                let prompt_tokens = toks.len();
                let hashes = (!zdr).then(|| {
                    rolling_tenant_prefix_hashes_64(tenant_id, &toks, session_id.as_deref())
                });
                let cancel = Arc::new(AtomicBool::new(false));
                let _guard = CancelGuard(Arc::clone(&cancel));
                let mut rx = rt.worker.submit_generate(
                    tenant_id.to_string(),
                    session_id.clone(),
                    toks,
                    hashes,
                    parse_sampling_with_defaults(&v, cfg),
                    !zdr,
                    cancel,
                );
                let mut out_ids = Vec::new();
                let mut reused_tokens = 0usize;
                let mut ttft_ms = 0.0f64;
                let mut finish = "stop";
                let mut splitter = MuseStreamSplitter::new();
                let mut cancelled = false;
                let mut oc_tmp = [0u8; 4096];
                loop {
                    tokio::select! {
                        ev_opt = rx.recv() => {
                            let Some(ev) = ev_opt else { break; };
                            match ev {
                                WorkerEvent::Start { cached_tokens, .. } => {
                                    reused_tokens = cached_tokens;
                                }
                                WorkerEvent::Token { token_id, .. } => {
                                    if out_ids.is_empty() {
                                        ttft_ms = t_req.elapsed().as_secs_f64() * 1000.0;
                                    }
                                    out_ids.push(token_id);
                                    let piece = String::from_utf8_lossy(
                                        rt.tokenizer.decode_token_bytes(token_id),
                                    )
                                    .into_owned();
                                    for sd in splitter.push(&piece) {
                                        let payload = match sd {
                                            StreamDelta::Reasoning(s) => json!({"type": "reasoning", "session_id": session_id, "text": s, "delta": s}),
                                            StreamDelta::Visible(s) => json!({"type": "delta", "session_id": session_id, "text": s, "delta": s}),
                                            StreamDelta::ToolCall(_) => continue,
                                        };
                                        socket
                                            .write_all(&encode_server_text_frame(&payload.to_string()))
                                            .await?;
                                    }
                                }
                                WorkerEvent::Done { finish_reason, .. } => {
                                    finish = finish_reason;
                                    break;
                                }
                                WorkerEvent::Error(_) => break,
                            }
                        }
                        rd = socket.read(&mut oc_tmp) => {
                            let n = rd?;
                            if n == 0 {
                                return Ok(());
                            }
                            buf.extend_from_slice(&oc_tmp[..n]);
                            while buf.len() >= 2 {
                                let Ok((frame, used)) = decode_client_frame(&buf) else {
                                    break;
                                };
                                buf.drain(..used);
                                match frame.opcode {
                                    WsOpcode::Close => {
                                        let _ = socket.write_all(&encode_ws_close_code(1000)).await;
                                        return Ok(());
                                    }
                                    WsOpcode::Ping => {
                                        socket
                                            .write_all(&encode_server_frame(WsOpcode::Pong, &frame.payload))
                                            .await?;
                                    }
                                    WsOpcode::Text => {
                                        if let Ok(cv) = serde_json::from_slice::<Value>(&frame.payload) {
                                            match cv.get("type").and_then(|x| x.as_str()).unwrap_or("") {
                                                "cancel" => {
                                                    cancelled = true;
                                                    break;
                                                }
                                                "ping" => {
                                                    socket
                                                        .write_all(&encode_server_text_frame(&json!({"type": "pong"}).to_string()))
                                                        .await?;
                                                }
                                                _ => {}
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            }
                            if cancelled {
                                break;
                            }
                        }
                    }
                }
                if cancelled {
                    drop(_guard);
                    socket
                        .write_all(&encode_server_text_frame(
                            &json!({"type": "cancelled", "session_id": session_id}).to_string(),
                        ))
                        .await?;
                    continue;
                }
                for sd in splitter.finish() {
                    let payload = match sd {
                        StreamDelta::Reasoning(s) => json!({"type": "reasoning", "session_id": session_id, "text": s, "delta": s}),
                        StreamDelta::Visible(s) => json!({"type": "delta", "session_id": session_id, "text": s, "delta": s}),
                        StreamDelta::ToolCall(_) => continue,
                    };
                    socket
                        .write_all(&encode_server_text_frame(&payload.to_string()))
                        .await?;
                }
                let raw = rt.tokenizer.decode(&out_ids);
                let (reasoning, visible, tool_calls) = split_muse_stream_output(&raw);
                let (_, tc_json) = build_responses_output_items(&reasoning, &visible, &tool_calls);
                if !text.is_empty() {
                    staged_msgs.push(json!({"role": "user", "content": text}));
                }
                let mut a_msg = json!({"role": "assistant", "content": visible});
                if !reasoning.is_empty() {
                    a_msg["reasoning_content"] = json!(reasoning);
                }
                if !tc_json.is_empty() {
                    a_msg["tool_calls"] = json!(tc_json);
                }
                staged_msgs.push(a_msg);
                last_stable_tokens = prompt_tokens;
                let total_ms = t_req.elapsed().as_secs_f64() * 1000.0;
                socket
                    .write_all(&encode_server_text_frame(
                        &json!({
                            "type": "done",
                            "session_id": session_id,
                            "finish_reason": finish,
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": out_ids.len(),
                            "reused_tokens": reused_tokens,
                            "ttft_ms": ttft_ms,
                            "total_ms": total_ms,
                            "reasoning": reasoning,
                            "text": visible,
                            "tool_calls": if tc_json.is_empty() { Value::Null } else { Value::Array(tc_json) }
                        })
                        .to_string(),
                    ))
                    .await?;
            }
            _ => {}
        }
    }
    Ok(())
}
