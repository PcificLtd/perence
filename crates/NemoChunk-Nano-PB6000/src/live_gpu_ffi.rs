use std::borrow::Cow;
use std::collections::VecDeque;
#[cfg(feature = "cuda")]
use std::ffi::CString;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, RwLock, mpsc as std_mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::mpsc as tokio_mpsc;

use crate::PRO6000_SM_COUNT;
use crate::green_ctx_scheduler::{
    GreenCtxSchedulerBank, MixedDispatchMode, OverlapDecisionInputs, SmPartitionProfile,
};
use crate::long_context_watchdog::{LiveLoopGuard, LoopAction};

use crate::model_config::{
    ARGS_TOKEN_ID, AVAILABLE_TOOLS_END_ID, AVAILABLE_TOOLS_START_ID, BOS_TOKEN_ID,
    CALL_ID_TOKEN_ID, EOS_TOKEN_ID, INST_END_TOKEN_ID, INST_START_TOKEN_ID,
    MODEL_SETTINGS_END_ID, MODEL_SETTINGS_START_ID, ReasoningEffort, SYSTEM_PROMPT_END_ID,
    SYSTEM_PROMPT_START_ID, THINK_END_TOKEN_ID, THINK_START_TOKEN_ID, TOOL_CALLS_TOKEN_ID,
    TOOL_RESULTS_END_ID, TOOL_RESULTS_START_ID,
};
use crate::ncbin_loader::TekkenTokenizer;

pub const IMG_TOKEN_ID: u32 = 10;
pub const IMG_BREAK_TOKEN_ID: u32 = 12;
pub const IMG_END_TOKEN_ID: u32 = 13;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionImageSpan {
    pub merged_h: usize,
    pub merged_w: usize,
}

#[derive(Debug, Clone)]
pub struct EncodedVisionImage {
    pub span: VisionImageSpan,
    pub embeds_bf16_u16: Vec<u16>,
}

pub struct VisionEmbedLruCache {
    capacity: usize,
    entries: VecDeque<(String, EncodedVisionImage)>,
}

impl VisionEmbedLruCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: VecDeque::with_capacity(capacity.max(1)),
        }
    }

    pub fn get(&mut self, url: &str) -> Option<EncodedVisionImage> {
        let pos = self.entries.iter().position(|(k, _)| k == url)?;
        let entry = self.entries.remove(pos)?;
        let val = entry.1.clone();
        self.entries.push_back(entry);
        Some(val)
    }

    pub fn insert(&mut self, url: &str, val: EncodedVisionImage) {
        if let Some(pos) = self.entries.iter().position(|(k, _)| k == url) {
            self.entries.remove(pos);
        }
        while self.entries.len() >= self.capacity {
            self.entries.pop_front();
        }
        self.entries.push_back((url.to_string(), val));
    }
}

pub struct VisionEncoderClient {
    io: Mutex<(Child, ChildStdin, BufReader<ChildStdout>)>,
    cache: Mutex<VisionEmbedLruCache>,
}

impl VisionEncoderClient {
    pub fn spawn(worker_script: &Path, weights_path: &Path) -> Result<Self> {
        let mut child = Command::new("python3")
            .arg(worker_script)
            .arg(weights_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| anyhow::anyhow!("vision worker missing stdin"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| anyhow::anyhow!("vision worker missing stdout"))?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| anyhow::anyhow!("vision worker missing stderr"))?;

        let (ready_tx, ready_rx) = std_mpsc::channel::<bool>();
        std::thread::spawn(move || {
            let mut tx_opt = Some(ready_tx);
            let reader = BufReader::new(stderr);
            for line in reader.lines().map_while(Result::ok) {
                eprintln!("{line}");
                if line.contains("PIXTRAL_VISION_READY:")
                    && let Some(tx) = tx_opt.take()
                {
                    let _ = tx.send(true);
                }
            }
            if let Some(tx) = tx_opt.take() {
                let _ = tx.send(false);
            }
        });

        match ready_rx.recv_timeout(Duration::from_secs(60)) {
            Ok(true) => Ok(Self {
                io: Mutex::new((child, stdin, BufReader::new(stdout))),
                cache: Mutex::new(VisionEmbedLruCache::new(32)),
            }),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                bail!("Pixtral vision worker failed to emit PIXTRAL_VISION_READY within 60s");
            }
        }
    }

    pub fn encode_image_url(&self, url: &str) -> Result<EncodedVisionImage> {
        if let Ok(mut cache) = self.cache.lock()
            && let Some(hit) = cache.get(url)
        {
            return Ok(hit);
        }
        let mut guard = self.io.lock().expect("vision worker lock");
        if let Ok(mut cache) = self.cache.lock()
            && let Some(hit) = cache.get(url)
        {
            return Ok(hit);
        }
        let line = serde_json::json!({ "url": url }).to_string();
        guard.1.write_all(line.as_bytes())?;
        guard.1.write_all(b"\n")?;
        guard.1.flush()?;

        let mut hdr = [0u8; 12];
        guard.2.read_exact(&mut hdr)?;
        let status = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
        let mh = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
        let mw = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
        if status != 0 || mh == 0 || mw == 0 || mh > 64 || mw > 64 {
            bail!("vision encoder failed for image URL (status={status}, mh={mh}, mw={mw})");
        }
        let n_u16 = mh * mw * 3072;
        let mut raw = vec![0u8; n_u16 * 2];
        guard.2.read_exact(&mut raw)?;
        let embeds_bf16_u16: Vec<u16> = raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let encoded = EncodedVisionImage {
            span: VisionImageSpan {
                merged_h: mh,
                merged_w: mw,
            },
            embeds_bf16_u16,
        };
        if let Ok(mut cache) = self.cache.lock() {
            cache.insert(url, encoded.clone());
        }
        Ok(encoded)
    }
}

impl Drop for VisionEncoderClient {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.io.lock() {
            let _ = guard.0.kill();
            let _ = guard.0.wait();
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PrefixCacheMode {
    #[default]
    Gpu,
    Host,
    Off,
}

impl PrefixCacheMode {
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "gpu" | "zerocopy" => Some(Self::Gpu),
            "host" => Some(Self::Host),
            "off" | "none" | "disabled" => Some(Self::Off),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gpu => "gpu",
            Self::Host => "host",
            Self::Off => "off",
        }
    }

    pub const fn to_ffi_i32(self) -> i32 {
        match self {
            Self::Gpu => 0,
            Self::Host => 1,
            Self::Off => 2,
        }
    }

    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Host,
            2 => Self::Off,
            _ => Self::Gpu,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct Pro6000EngineStats {
    pub total_prefill_tokens: u64,
    pub total_decode_tokens: u64,
    pub total_mtp_steps: u64,
    pub total_mtp_accepted: u64,
    pub last_decode_ms: f64,
    pub boot_seconds: f64,
    pub weights_bytes: u64,
    pub max_slots: i32,
    pub total_kv_pages: i32,
    pub free_kv_pages: i32,
    pub reclaimable_kv_pages: i32,
    pub gpu_cached_snapshots: i32,
    pub host_cached_snapshots: i32,
    pub prefix_cache_mode: i32,
    pub mtp_accept_hist: [u32; 4],
    pub mtp_avg_draft_conf: f64,
    pub mtp_accept_hist6: [u32; 6],
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn pro6000_engine_create(
        ncbin_path: *const std::ffi::c_char,
        delta_l2_path: *const std::ffi::c_char,
        max_slots: i32,
        max_ctx_tokens: i32,
        enable_mtp: i32,
    ) -> *mut std::ffi::c_void;
    fn pro6000_engine_destroy(handle: *mut std::ffi::c_void);
    fn pro6000_engine_release_slot(handle: *mut std::ffi::c_void, slot_idx: i32) -> i32;
    fn pro6000_engine_set_prefix_cache_mode(handle: *mut std::ffi::c_void, mode: i32) -> i32;
    fn pro6000_engine_clear_prefix_cache(handle: *mut std::ffi::c_void) -> i32;
    fn pro6000_engine_pin_current_thread_to_gpu_numa(handle: *mut std::ffi::c_void) -> i32;
    fn pro6000_engine_green_ctx_ready(handle: *mut std::ffi::c_void) -> i32;
    fn pro6000_engine_set_green_profile(
        handle: *mut std::ffi::c_void,
        profile: i32,
        out_pf_sms: *mut i32,
        out_dec_sms: *mut i32,
    ) -> i32;
    fn pro6000_engine_snapshot_prefix_on(
        handle: *mut std::ffi::c_void,
        slot_idx: i32,
        prefix_hash: u64,
        vision_digest: u64,
        prefix_tokens: *const u32,
        prefix_len: i32,
        caller_is_decode: i32,
    ) -> i32;
    fn pro6000_engine_restore_prefix(
        handle: *mut std::ffi::c_void,
        slot_idx: i32,
        prefix_hash: u64,
        vision_digest: u64,
        prefix_tokens: *const u32,
        prefix_len: i32,
    ) -> i32;
    fn pro6000_engine_restore_longest_prefix(
        handle: *mut std::ffi::c_void,
        slot_idx: i32,
        prefix_hashes: *const u64,
        prefix_lens: *const i32,
        vision_digests: *const u64,
        num_candidates: i32,
        full_tokens: *const u32,
        full_tokens_len: i32,
    ) -> i32;
    fn pro6000_engine_prefill_chunk(
        handle: *mut std::ffi::c_void,
        slot_idx: i32,
        token_ids: *const u32,
        total_tokens: i32,
        chunk_start: i32,
        chunk_len: i32,
        img_positions: *const i32,
        img_embeds_bf16: *const u16,
        num_img_tokens: i32,
        sample_next: i32,
        temperature: f32,
        top_p: f32,
        min_p: f32,
        seed: u64,
        out_next_token: *mut u32,
    ) -> i32;
    fn pro6000_engine_prefill_and_sample(
        handle: *mut std::ffi::c_void,
        slot_idx: i32,
        token_ids: *const u32,
        num_tokens: i32,
        start_pos: i32,
        sample_next: i32,
        temperature: f32,
        top_p: f32,
        min_p: f32,
        seed: u64,
        out_next_token: *mut u32,
    ) -> i32;
    fn pro6000_engine_prefill_with_embeds(
        handle: *mut std::ffi::c_void,
        slot_idx: i32,
        token_ids: *const u32,
        num_tokens: i32,
        start_pos: i32,
        img_positions: *const i32,
        img_embeds_bf16: *const u16,
        num_img_tokens: i32,
        sample_next: i32,
        temperature: f32,
        top_p: f32,
        min_p: f32,
        seed: u64,
        out_next_token: *mut u32,
    ) -> i32;
    fn pro6000_engine_decode_step(
        handle: *mut std::ffi::c_void,
        slot_idx: i32,
        last_token: u32,
        temperature: f32,
        top_p: f32,
        min_p: f32,
        seed: u64,
        out_next_token: *mut u32,
    ) -> i32;
    fn pro6000_engine_decode_mtp_step(
        handle: *mut std::ffi::c_void,
        slot_idx: i32,
        last_token: u32,
        requested_depth: i32,
        gen_step: u64,
        temperature: f32,
        top_p: f32,
        min_p: f32,
        base_seed: u64,
        out_tokens: *mut u32,
        out_num_emitted: *mut i32,
    ) -> i32;
    fn pro6000_engine_decode_batch_step(
        handle: *mut std::ffi::c_void,
        slot_ids: *const i32,
        last_tokens: *const u32,
        temperatures: *const f32,
        top_ps: *const f32,
        min_ps: *const f32,
        seeds: *const u64,
        batch_size: i32,
        out_next_tokens: *mut u32,
    ) -> i32;
    fn pro6000_engine_stats(handle: *mut std::ffi::c_void, out: *mut Pro6000EngineStats);
    fn pro6000_engine_is_poisoned(handle: *mut std::ffi::c_void) -> i32;
}

#[derive(Debug, Clone, Copy)]
pub struct LiveSamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u64,
}

pub struct LiveGpuEngine {
    #[cfg(feature = "cuda")]
    handle: *mut std::ffi::c_void,
    max_slots: usize,
    slot_pool: Mutex<Vec<usize>>,
    prefix_cache_mode: AtomicU8,
}

#[cfg(feature = "cuda")]
unsafe impl Send for LiveGpuEngine {}
#[cfg(feature = "cuda")]
unsafe impl Sync for LiveGpuEngine {}

#[derive(Debug, Clone, Copy)]
pub struct VisionPrefillBatch<'a> {
    pub img_positions: &'a [usize],
    pub img_embeds_bf16: &'a [u16],
}

impl LiveGpuEngine {
    pub fn open(
        ncbin_path: &Path,
        delta_l2_path: Option<&Path>,
        max_slots: usize,
        max_ctx_tokens: usize,
        enable_mtp: bool,
    ) -> Result<Self> {
        #[cfg(feature = "cuda")]
        {
            let nc_c = CString::new(ncbin_path.to_string_lossy().as_ref())?;
            let dl_c = delta_l2_path
                .map(|p| CString::new(p.to_string_lossy().as_ref()))
                .transpose()?;
            let dl_ptr = dl_c.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());
            let slots = max_slots.clamp(1, 64);
            let ctx = max_ctx_tokens.clamp(4096, 1_048_576);
            let handle = unsafe {
                pro6000_engine_create(
                    nc_c.as_ptr(),
                    dl_ptr,
                    slots as i32,
                    ctx as i32,
                    i32::from(enable_mtp),
                )
            };
            if handle.is_null() {
                bail!(
                    "failed to initialize live RTX PRO 6000 sm_120a engine from {}",
                    ncbin_path.display()
                );
            }
            let free: Vec<usize> = (0..slots).rev().collect();
            Ok(Self {
                handle,
                max_slots: slots,
                slot_pool: Mutex::new(free),
                prefix_cache_mode: AtomicU8::new(PrefixCacheMode::Gpu.to_ffi_i32() as u8),
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (ncbin_path, delta_l2_path, max_slots, max_ctx_tokens, enable_mtp);
            bail!("NemoChunk-Nano-PB6000 compiled without --features cuda")
        }
    }

    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    pub fn free_slots(&self) -> usize {
        self.slot_pool.lock().expect("slot pool").len()
    }

    pub fn acquire_slot(&self) -> Option<usize> {
        self.slot_pool.lock().expect("slot pool").pop()
    }

    pub fn acquire_slot_guard(self: &Arc<Self>) -> Option<SlotGuard> {
        self.acquire_slot().map(|slot| SlotGuard {
            engine: Arc::clone(self),
            slot,
        })
    }

    pub fn release_slot(&self, slot: usize) {
        #[cfg(feature = "cuda")]
        unsafe {
            let _ = pro6000_engine_release_slot(self.handle, slot as i32);
        }
        let mut pool = self.slot_pool.lock().expect("slot pool");
        if !pool.contains(&slot) {
            pool.push(slot);
        }
    }

    pub fn set_prefix_cache_mode(&self, mode: PrefixCacheMode) -> Result<()> {
        #[cfg(feature = "cuda")]
        {
            let rc = unsafe {
                pro6000_engine_set_prefix_cache_mode(self.handle, mode.to_ffi_i32())
            };
            if rc != 0 {
                bail!("pro6000_engine_set_prefix_cache_mode failed with rc={rc}");
            }
        }
        self.prefix_cache_mode
            .store(mode.to_ffi_i32() as u8, Ordering::Relaxed);
        Ok(())
    }

    pub fn prefix_cache_mode(&self) -> PrefixCacheMode {
        PrefixCacheMode::from_u8(self.prefix_cache_mode.load(Ordering::Relaxed))
    }

    pub fn clear_prefix_cache(&self) {
        #[cfg(feature = "cuda")]
        unsafe {
            pro6000_engine_clear_prefix_cache(self.handle);
        }
    }

    pub fn restore_prefix(
        &self,
        slot: usize,
        prefix_hash: u64,
        vision_digest: u64,
        prefix_tokens: &[u32],
    ) -> usize {
        #[cfg(feature = "cuda")]
        {
            let n = unsafe {
                pro6000_engine_restore_prefix(
                    self.handle,
                    slot as i32,
                    prefix_hash,
                    vision_digest,
                    prefix_tokens.as_ptr(),
                    prefix_tokens.len() as i32,
                )
            };
            n.max(0) as usize
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (slot, prefix_hash, vision_digest, prefix_tokens);
            0
        }
    }

    pub fn restore_longest_prefix(
        &self,
        slot: usize,
        rolling: &[(usize, u64, u64)],
        prompt_tokens: &[u32],
    ) -> usize {
        #[cfg(feature = "cuda")]
        {
            let prompt_len = prompt_tokens.len();
            let mut hashes = Vec::with_capacity(rolling.len());
            let mut lens = Vec::with_capacity(rolling.len());
            let mut vds = Vec::with_capacity(rolling.len());
            for &(probe_len, h, vd) in rolling.iter().rev() {
                if probe_len < prompt_len && probe_len > 0 {
                    hashes.push(h);
                    lens.push(probe_len as i32);
                    vds.push(vd);
                }
            }
            if hashes.is_empty() {
                return 0;
            }
            let n = unsafe {
                pro6000_engine_restore_longest_prefix(
                    self.handle,
                    slot as i32,
                    hashes.as_ptr(),
                    lens.as_ptr(),
                    vds.as_ptr(),
                    hashes.len() as i32,
                    prompt_tokens.as_ptr(),
                    prompt_len as i32,
                )
            };
            n.max(0) as usize
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (slot, rolling, prompt_tokens);
            0
        }
    }

    pub fn green_ctx_ready(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            unsafe { pro6000_engine_green_ctx_ready(self.handle) != 0 }
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    pub fn set_green_profile(&self, profile: i32) -> (i32, i32, i32) {
        #[cfg(feature = "cuda")]
        {
            let mut pf_sms: i32 = PRO6000_SM_COUNT as i32;
            let mut dec_sms: i32 = 0;
            let active = unsafe {
                pro6000_engine_set_green_profile(
                    self.handle,
                    profile,
                    &mut pf_sms,
                    &mut dec_sms,
                )
            };
            (active, pf_sms, dec_sms)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = profile;
            (0, PRO6000_SM_COUNT as i32, 0)
        }
    }

    pub fn pin_current_thread_to_gpu_numa(&self) -> Option<i32> {
        #[cfg(feature = "cuda")]
        {
            let node = unsafe { pro6000_engine_pin_current_thread_to_gpu_numa(self.handle) };
            (node >= 0).then_some(node)
        }
        #[cfg(not(feature = "cuda"))]
        {
            None
        }
    }

    pub fn snapshot_prefix_with_mode(
        &self,
        slot: usize,
        prefix_hash: u64,
        vision_digest: u64,
        tokens: &[u32],
        caller_mode: i32,
    ) -> Result<usize> {
        #[cfg(feature = "cuda")]
        {
            let n = unsafe {
                pro6000_engine_snapshot_prefix_on(
                    self.handle,
                    slot as i32,
                    prefix_hash,
                    vision_digest,
                    tokens.as_ptr(),
                    tokens.len() as i32,
                    caller_mode,
                )
            };
            if n < 0 {
                bail!("pro6000_engine_snapshot_prefix_on failed");
            }
            Ok(n as usize)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (slot, prefix_hash, vision_digest, tokens, caller_mode);
            bail!("cuda disabled")
        }
    }

    pub fn snapshot_prefix_on(
        &self,
        slot: usize,
        prefix_hash: u64,
        vision_digest: u64,
        tokens: &[u32],
        caller_is_decode: bool,
    ) -> Result<usize> {
        self.snapshot_prefix_with_mode(
            slot,
            prefix_hash,
            vision_digest,
            tokens,
            i32::from(caller_is_decode),
        )
    }

    pub fn snapshot_prefix(
        &self,
        slot: usize,
        prefix_hash: u64,
        vision_digest: u64,
        tokens: &[u32],
    ) -> Result<usize> {
        self.snapshot_prefix_on(slot, prefix_hash, vision_digest, tokens, false)
    }

    pub fn prefill_and_sample(
        &self,
        slot: usize,
        tokens: &[u32],
        start_pos: usize,
        sample_next: bool,
        sampling: LiveSamplingParams,
    ) -> Result<u32> {
        #[cfg(feature = "cuda")]
        {
            let mut next_tok: u32 = EOS_TOKEN_ID;
            let rc = unsafe {
                pro6000_engine_prefill_and_sample(
                    self.handle,
                    slot as i32,
                    tokens.as_ptr(),
                    tokens.len() as i32,
                    start_pos as i32,
                    i32::from(sample_next),
                    sampling.temperature,
                    sampling.top_p,
                    sampling.min_p,
                    sampling.seed,
                    &mut next_tok,
                )
            };
            if rc != 0 {
                bail!("pro6000_engine_prefill_and_sample failed with rc={rc}");
            }
            Ok(next_tok)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (slot, tokens, start_pos, sample_next, sampling);
            bail!("cuda disabled")
        }
    }

    pub fn prefill_chunk(
        &self,
        slot: usize,
        tokens: &[u32],
        chunk: std::ops::Range<usize>,
        vision: Option<VisionPrefillBatch<'_>>,
        sample_next: bool,
        sampling: LiveSamplingParams,
    ) -> Result<u32> {
        let chunk_start = chunk.start;
        let chunk_len = chunk.end.saturating_sub(chunk.start);
        if slot >= self.max_slots {
            bail!("prefill_chunk slot {slot} out of range");
        }
        if chunk_len == 0 || chunk.end > tokens.len() {
            bail!(
                "prefill_chunk invalid range {chunk_start}..{} for len {}",
                chunk.end,
                tokens.len()
            );
        }
        if let Some(v) = vision
            && v.img_embeds_bf16.len() != v.img_positions.len().saturating_mul(3072)
        {
            bail!(
                "vision embedding length mismatch: {} u16s for {} positions",
                v.img_embeds_bf16.len(),
                v.img_positions.len()
            );
        }
        #[cfg(feature = "cuda")]
        {
            let pos_i32: Vec<i32> = vision
                .map(|v| v.img_positions.iter().map(|&p| p as i32).collect())
                .unwrap_or_default();
            let (pos_ptr, emb_ptr, num_img) = match vision {
                Some(v) if !pos_i32.is_empty() => {
                    (pos_i32.as_ptr(), v.img_embeds_bf16.as_ptr(), pos_i32.len() as i32)
                }
                _ => (std::ptr::null(), std::ptr::null(), 0),
            };
            let mut next_tok: u32 = EOS_TOKEN_ID;
            let rc = unsafe {
                pro6000_engine_prefill_chunk(
                    self.handle,
                    slot as i32,
                    tokens.as_ptr(),
                    tokens.len() as i32,
                    chunk_start as i32,
                    chunk_len as i32,
                    pos_ptr,
                    emb_ptr,
                    num_img,
                    i32::from(sample_next),
                    sampling.temperature,
                    sampling.top_p,
                    sampling.min_p,
                    sampling.seed,
                    &mut next_tok,
                )
            };
            if rc != 0 {
                bail!("pro6000_engine_prefill_chunk failed with rc={rc}");
            }
            Ok(next_tok)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (slot, tokens, chunk_start, chunk_len, vision, sample_next, sampling);
            bail!("cuda disabled")
        }
    }

    pub fn prefill_with_embeds(
        &self,
        slot: usize,
        tokens: &[u32],
        start_pos: usize,
        vision: VisionPrefillBatch<'_>,
        sample_next: bool,
        sampling: LiveSamplingParams,
    ) -> Result<u32> {
        if vision.img_positions.is_empty() && vision.img_embeds_bf16.is_empty() {
            return self.prefill_and_sample(slot, tokens, start_pos, sample_next, sampling);
        }
        if vision.img_embeds_bf16.len() != vision.img_positions.len().saturating_mul(3072) {
            bail!(
                "vision embedding length mismatch: {} u16s for {} positions",
                vision.img_embeds_bf16.len(),
                vision.img_positions.len()
            );
        }
        #[cfg(feature = "cuda")]
        {
            let pos_i32: Vec<i32> = vision.img_positions.iter().map(|&p| p as i32).collect();
            let mut next_tok: u32 = EOS_TOKEN_ID;
            let rc = unsafe {
                pro6000_engine_prefill_with_embeds(
                    self.handle,
                    slot as i32,
                    tokens.as_ptr(),
                    tokens.len() as i32,
                    start_pos as i32,
                    pos_i32.as_ptr(),
                    vision.img_embeds_bf16.as_ptr(),
                    pos_i32.len() as i32,
                    i32::from(sample_next),
                    sampling.temperature,
                    sampling.top_p,
                    sampling.min_p,
                    sampling.seed,
                    &mut next_tok,
                )
            };
            if rc != 0 {
                bail!("pro6000_engine_prefill_with_embeds failed with rc={rc}");
            }
            Ok(next_tok)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (slot, tokens, start_pos, vision, sample_next, sampling);
            bail!("cuda disabled")
        }
    }

    pub fn decode_step(
        &self,
        slot: usize,
        last_token: u32,
        sampling: LiveSamplingParams,
    ) -> Result<u32> {
        #[cfg(feature = "cuda")]
        {
            let mut next_tok: u32 = EOS_TOKEN_ID;
            let rc = unsafe {
                pro6000_engine_decode_step(
                    self.handle,
                    slot as i32,
                    last_token,
                    sampling.temperature,
                    sampling.top_p,
                    sampling.min_p,
                    sampling.seed,
                    &mut next_tok,
                )
            };
            if rc != 0 {
                bail!("pro6000_engine_decode_step failed with rc={rc}");
            }
            Ok(next_tok)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (slot, last_token, sampling);
            bail!("cuda disabled")
        }
    }

    pub fn decode_mtp_step_buf(
        &self,
        slot: usize,
        last_token: u32,
        depth: usize,
        gen_step: u64,
        sampling: LiveSamplingParams,
    ) -> Result<([u32; 6], usize)> {
        if slot >= self.max_slots {
            bail!("decode_mtp_step slot {slot} out of range");
        }
        #[cfg(feature = "cuda")]
        {
            let mut out = [EOS_TOKEN_ID; 6];
            let mut emitted: i32 = 0;
            let rc = unsafe {
                pro6000_engine_decode_mtp_step(
                    self.handle,
                    slot as i32,
                    last_token,
                    depth.clamp(0, 5) as i32,
                    gen_step,
                    sampling.temperature,
                    sampling.top_p,
                    sampling.min_p,
                    sampling.seed,
                    out.as_mut_ptr(),
                    &mut emitted,
                )
            };
            if rc != 0 {
                bail!("pro6000_engine_decode_mtp_step failed with rc={rc}");
            }
            let n = (emitted as usize).clamp(1, 6);
            Ok((out, n))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (slot, last_token, depth, gen_step, sampling);
            bail!("cuda disabled")
        }
    }

    pub fn decode_mtp_step(
        &self,
        slot: usize,
        last_token: u32,
        depth: usize,
        gen_step: u64,
        sampling: LiveSamplingParams,
    ) -> Result<Vec<u32>> {
        let (out, n) = self.decode_mtp_step_buf(slot, last_token, depth, gen_step, sampling)?;
        Ok(out[..n].to_vec())
    }

    pub fn decode_batch_step(
        &self,
        slots: &[usize],
        last_tokens: &[u32],
        samplings: &[LiveSamplingParams],
    ) -> Result<Vec<u32>> {
        if slots.is_empty() || slots.len() != last_tokens.len() || slots.len() != samplings.len() {
            bail!("decode_batch_step mismatched batch inputs");
        }
        let mut seen_mask: u64 = 0;
        for &s in slots {
            if s >= self.max_slots || s >= 64 {
                bail!("decode_batch_step slot {s} out of range");
            }
            let bit = 1u64 << s;
            if (seen_mask & bit) != 0 {
                bail!("decode_batch_step duplicate slot {s}");
            }
            seen_mask |= bit;
        }
        #[cfg(feature = "cuda")]
        {
            let b = slots.len();
            let slot_i32: Vec<i32> = slots.iter().map(|&s| s as i32).collect();
            let temps: Vec<f32> = samplings.iter().map(|s| s.temperature).collect();
            let top_ps: Vec<f32> = samplings.iter().map(|s| s.top_p).collect();
            let min_ps: Vec<f32> = samplings.iter().map(|s| s.min_p).collect();
            let seeds: Vec<u64> = samplings.iter().map(|s| s.seed).collect();
            let mut out = vec![EOS_TOKEN_ID; b];
            let rc = unsafe {
                pro6000_engine_decode_batch_step(
                    self.handle,
                    slot_i32.as_ptr(),
                    last_tokens.as_ptr(),
                    temps.as_ptr(),
                    top_ps.as_ptr(),
                    min_ps.as_ptr(),
                    seeds.as_ptr(),
                    b as i32,
                    out.as_mut_ptr(),
                )
            };
            if rc != 0 {
                bail!("pro6000_engine_decode_batch_step failed with rc={rc}");
            }
            Ok(out)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (slots, last_tokens, samplings);
            bail!("cuda disabled")
        }
    }

    pub fn stats(&self) -> Pro6000EngineStats {
        #[cfg(feature = "cuda")]
        {
            let mut out = Pro6000EngineStats::default();
            unsafe { pro6000_engine_stats(self.handle, &mut out) };
            out
        }
        #[cfg(not(feature = "cuda"))]
        {
            Pro6000EngineStats::default()
        }
    }

    pub fn is_poisoned(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            unsafe { pro6000_engine_is_poisoned(self.handle) != 0 }
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }
}

impl Drop for LiveGpuEngine {
    fn drop(&mut self) {
        #[cfg(feature = "cuda")]
        if !self.handle.is_null() {
            unsafe { pro6000_engine_destroy(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

pub struct SlotGuard {
    engine: Arc<LiveGpuEngine>,
    slot: usize,
}

impl SlotGuard {
    pub fn slot(&self) -> usize {
        self.slot
    }
}

impl Drop for SlotGuard {
    fn drop(&mut self) {
        self.engine.release_slot(self.slot);
    }
}

#[derive(Debug, Default)]
pub struct Utf8StreamDecoder {
    pending: Vec<u8>,
}

impl Utf8StreamDecoder {
    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        if bytes.is_empty() {
            return String::new();
        }
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        let s = std::str::from_utf8(&self.pending[..valid_up_to])
                            .expect("valid utf8 prefix");
                        out.push_str(s);
                        self.pending.drain(..valid_up_to);
                        continue;
                    }
                    if let Some(err_len) = err.error_len() {

                        out.push('\u{FFFD}');
                        self.pending.drain(..err_len);
                    } else {

                        break;
                    }
                }
            }
        }
        out
    }

    pub fn flush_remaining(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

#[derive(Debug)]
pub struct StopStringFilter {
    stops: Vec<String>,
    max_hold: usize,
    pending: String,
    triggered: bool,
}

impl StopStringFilter {
    pub fn new(stops: Vec<String>) -> Self {
        let filtered: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        let max_hold = filtered
            .iter()
            .map(|s| s.len().saturating_sub(1))
            .max()
            .unwrap_or(0);
        Self {
            stops: filtered,
            max_hold,
            pending: String::new(),
            triggered: false,
        }
    }

    pub fn is_triggered(&self) -> bool {
        self.triggered
    }

    pub fn push(&mut self, piece: &str) -> (String, bool) {
        if self.stops.is_empty() {
            return (piece.to_string(), false);
        }
        if self.triggered {
            return (String::new(), true);
        }
        self.pending.push_str(piece);
        let mut earliest: Option<usize> = None;
        for st in &self.stops {
            if let Some(pos) = self.pending.find(st.as_str()) {
                earliest = Some(earliest.map_or(pos, |cur| cur.min(pos)));
            }
        }
        if let Some(cut) = earliest {
            self.triggered = true;
            let emit = self.pending[..cut].to_string();
            self.pending.clear();
            return (emit, true);
        }
        if self.pending.len() <= self.max_hold {
            return (String::new(), false);
        }
        let mut safe_end = self.pending.len() - self.max_hold;
        while safe_end > 0 && !self.pending.is_char_boundary(safe_end) {
            safe_end -= 1;
        }
        let emit = self.pending[..safe_end].to_string();
        self.pending.drain(..safe_end);
        (emit, false)
    }

    pub fn flush(&mut self) -> String {
        if self.triggered {
            self.pending.clear();
            return String::new();
        }
        std::mem::take(&mut self.pending)
    }
}

#[derive(Debug)]
pub enum LiveJobEvent {
    PrefillReady {
        cached_tokens: usize,
        restore_ms: f64,
    },
    Token(u32),
    Stopped,
    Done,
    Error(String),
}

pub type PrecomputedPrefixHashes = (Vec<(usize, u64, u64)>, u64, u64);

pub struct LiveJobRequest {
    pub prompt_tokens: Vec<u32>,
    pub img_positions: Vec<usize>,
    pub img_embeds_bf16: Vec<u16>,
    pub tenant_id: String,
    pub allow_cache: bool,
    pub precomputed_hashes: Option<PrecomputedPrefixHashes>,
    pub sampling: LiveSamplingParams,
    pub max_tokens: usize,
    pub enable_mtp: bool,
    pub cancel: Arc<AtomicBool>,
    pub tx: tokio_mpsc::UnboundedSender<LiveJobEvent>,
}

#[derive(Debug, Clone, Serialize)]
pub struct WarmPrefixAck {
    pub status: &'static str,
    pub prefix_tokens: usize,
    pub aligned_tokens: usize,
    pub cached_tokens: usize,
    pub cache_hit: bool,
    pub elapsed_ms: f64,
}

pub struct LiveWarmRequest {
    pub prompt_tokens: Vec<u32>,
    pub tenant_id: String,
    pub precomputed_hashes: Option<PrecomputedPrefixHashes>,
    pub ack_tx: Option<tokio::sync::oneshot::Sender<WarmPrefixAck>>,
}

#[derive(Default)]
struct LiveSchedulerCounters {
    active_slots: AtomicUsize,
    waiting_interactive: AtomicUsize,
    waiting_warm: AtomicUsize,
    in_progress_prefill: AtomicUsize,
    total_admitted: AtomicU64,
    total_completed: AtomicU64,
    total_cancelled: AtomicU64,
    total_warm_hits: AtomicU64,
    total_warm_misses: AtomicU64,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct LiveSchedulerSnapshot {
    pub active_slots: usize,
    pub waiting_interactive: usize,
    pub waiting_warm: usize,
    pub in_progress_prefill: usize,
    pub total_admitted: u64,
    pub total_completed: u64,
    pub total_cancelled: u64,
    pub total_warm_hits: u64,
    pub total_warm_misses: u64,
    pub token_cache_entries: usize,
    pub token_cache_bytes: usize,
    pub token_cache_max_bytes: usize,
    pub tokenize_workers_max: usize,
}

enum WorkerCommand {
    Generate(LiveJobRequest),
    WarmPrefix(LiveWarmRequest),
    ClearCache,
}

struct ActiveDecodeSlot {
    guard: SlotGuard,
    last_tok: u32,
    emitted: usize,
    max_tokens: usize,
    sampling: LiveSamplingParams,
    enable_mtp: bool,
    loop_guard: LiveLoopGuard,
    loop_escape_steps: u8,
    slot_tokens: Vec<u32>,
    running_hash: u64,
    vision_digest: u64,
    allow_cache: bool,
    cancel: Arc<AtomicBool>,
    tx: tokio_mpsc::UnboundedSender<LiveJobEvent>,
}

impl ActiveDecodeSlot {
    fn step_sampling(&self, gen_step: u64) -> LiveSamplingParams {
        let mut s = LiveSamplingParams {
            seed: self.sampling.seed ^ gen_step.wrapping_mul(STEP_SEED_MULT),
            ..self.sampling
        };
        if self.loop_escape_steps > 0 && s.temperature > 0.0 {
            s.temperature = (s.temperature + 0.15).min(1.25);
            s.top_p = s.top_p.min(0.95);
            s.min_p = s.min_p.max(0.02);
            s.seed ^= (self.loop_escape_steps as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        }
        s
    }
}

pub struct LiveBatchWorker {
    cmd_tx: std_mpsc::Sender<WorkerCommand>,
    engine: Arc<LiveGpuEngine>,
    counters: Arc<LiveSchedulerCounters>,
}

impl LiveBatchWorker {
    pub fn spawn(engine: Arc<LiveGpuEngine>) -> Self {
        let (cmd_tx, cmd_rx) = std_mpsc::channel::<WorkerCommand>();
        let eng_bg = Arc::clone(&engine);
        let counters = Arc::new(LiveSchedulerCounters::default());
        let counters_bg = Arc::clone(&counters);
        std::thread::Builder::new()
            .name("pro6000-gpu-worker".to_string())
            .spawn(move || run_gpu_worker_loop(eng_bg, cmd_rx, counters_bg))
            .expect("spawn pro6000 GPU worker thread");
        Self {
            cmd_tx,
            engine,
            counters,
        }
    }

    pub fn submit(&self, req: LiveJobRequest) -> Result<()> {
        self.counters
            .waiting_interactive
            .fetch_add(1, Ordering::Relaxed);
        self.cmd_tx
            .send(WorkerCommand::Generate(req))
            .map_err(|_| {
                self.counters
                    .waiting_interactive
                    .fetch_sub(1, Ordering::Relaxed);
                anyhow::anyhow!("GPU worker channel closed")
            })
    }

    pub fn warm_prefix_with_ack(
        &self,
        tenant_id: String,
        prompt_tokens: Vec<u32>,
    ) -> tokio::sync::oneshot::Receiver<WarmPrefixAck> {
        self.warm_prefix_with_hashes(tenant_id, prompt_tokens, None)
    }

    pub fn warm_prefix_with_hashes(
        &self,
        tenant_id: String,
        prompt_tokens: Vec<u32>,
        precomputed_hashes: Option<PrecomputedPrefixHashes>,
    ) -> tokio::sync::oneshot::Receiver<WarmPrefixAck> {
        let (ack_tx, ack_rx) = tokio::sync::oneshot::channel();
        let _ = self.cmd_tx.send(WorkerCommand::WarmPrefix(LiveWarmRequest {
            prompt_tokens,
            tenant_id,
            precomputed_hashes,
            ack_tx: Some(ack_tx),
        }));
        ack_rx
    }

    pub fn scheduler_snapshot(&self) -> LiveSchedulerSnapshot {
        let (tc_entries, tc_bytes, tc_max) = token_chunk_cache_stats();
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        LiveSchedulerSnapshot {
            active_slots: self.counters.active_slots.load(Ordering::Relaxed),
            waiting_interactive: self.counters.waiting_interactive.load(Ordering::Relaxed),
            waiting_warm: self.counters.waiting_warm.load(Ordering::Relaxed),
            in_progress_prefill: self.counters.in_progress_prefill.load(Ordering::Relaxed),
            total_admitted: self.counters.total_admitted.load(Ordering::Relaxed),
            total_completed: self.counters.total_completed.load(Ordering::Relaxed),
            total_cancelled: self.counters.total_cancelled.load(Ordering::Relaxed),
            total_warm_hits: self.counters.total_warm_hits.load(Ordering::Relaxed),
            total_warm_misses: self.counters.total_warm_misses.load(Ordering::Relaxed),
            token_cache_entries: tc_entries,
            token_cache_bytes: tc_bytes,
            token_cache_max_bytes: tc_max,
            tokenize_workers_max: crate::ncbin_loader::adaptive_tokenize_workers(usize::MAX, cores),
        }
    }

    pub fn clear_prefix_cache(&self) {
        let _ = self.cmd_tx.send(WorkerCommand::ClearCache);
    }

    pub fn engine(&self) -> &Arc<LiveGpuEngine> {
        &self.engine
    }
}

const PREFILL_INTERLEAVE_CHUNK_SOLO: usize = 4096;
const PREFILL_INTERLEAVE_CHUNK_2K: usize = 2048;
const PREFILL_INTERLEAVE_CHUNK: usize = 1024;
const PREFILL_INTERLEAVE_CHUNK_LIGHT: usize = 512;
const PREFILL_INTERLEAVE_CHUNK_MED: usize = 256;
const PREFILL_INTERLEAVE_CHUNK_ACTIVE: usize = 128;
const PREFILL_SNAPSHOT_STRIDE_SHORT: usize = 4_096;
const PREFILL_SNAPSHOT_SHORT_LIMIT: usize = 32_768;
const PREFILL_SNAPSHOT_STRIDE_LONG: usize = 16_384;

pub const fn should_snapshot_prefix_boundary(plen: usize) -> bool {
    if plen == 0 {
        false
    } else if plen <= PREFILL_SNAPSHOT_SHORT_LIMIT {
        plen.is_multiple_of(PREFILL_SNAPSHOT_STRIDE_SHORT)
    } else {
        plen.is_multiple_of(PREFILL_SNAPSHOT_STRIDE_LONG)
    }
}
const STEP_SEED_MULT: u64 = 0x9e37_79b9_7f4a_7c15;

pub const fn adaptive_prefill_chunk_cap(
    active_decode_slots: usize,
    remaining_prefill_tokens: usize,
) -> usize {
    if active_decode_slots == 0 {
        if remaining_prefill_tokens >= PREFILL_INTERLEAVE_CHUNK_SOLO {
            PREFILL_INTERLEAVE_CHUNK_SOLO
        } else if remaining_prefill_tokens >= PREFILL_INTERLEAVE_CHUNK_2K {
            PREFILL_INTERLEAVE_CHUNK_2K
        } else {
            PREFILL_INTERLEAVE_CHUNK
        }
    } else if active_decode_slots <= 2 {
        if remaining_prefill_tokens >= 2048 {
            PREFILL_INTERLEAVE_CHUNK_LIGHT
        } else {
            PREFILL_INTERLEAVE_CHUNK_MED
        }
    } else if active_decode_slots <= 8 {
        PREFILL_INTERLEAVE_CHUNK_MED
    } else {
        PREFILL_INTERLEAVE_CHUNK_ACTIVE
    }
}

pub const fn adaptive_prefill_chunk_cap_at_pos(
    active_decode_slots: usize,
    remaining_prefill_tokens: usize,
    max_pos: usize,
) -> usize {
    let base = adaptive_prefill_chunk_cap(active_decode_slots, remaining_prefill_tokens);
    if active_decode_slots != 0 {
        return base;
    }
    let pos_cap = if max_pos + 4096 <= 190_000 {
        PREFILL_INTERLEAVE_CHUNK_SOLO
    } else if max_pos + 2048 <= 380_000 {
        PREFILL_INTERLEAVE_CHUNK_2K
    } else if max_pos + 1024 <= 760_000 {
        PREFILL_INTERLEAVE_CHUNK
    } else {
        PREFILL_INTERLEAVE_CHUNK_LIGHT
    };
    if base < pos_cap { base } else { pos_cap }
}

pub const fn adaptive_prefill_tick_budget(active_decode_slots: usize, chunk_cap: usize) -> usize {
    if active_decode_slots == 0 {
        let scaled = chunk_cap * 8;
        if scaled > 8192 { 8192 } else { scaled }
    } else {
        chunk_cap
    }
}

pub const fn adaptive_prefill_tick_budget_at_pos(
    active_decode_slots: usize,
    chunk_cap: usize,
    max_pos: usize,
) -> usize {
    if active_decode_slots == 0 {
        if max_pos < 65_536 {
            let scaled = chunk_cap * 8;
            if scaled > 8192 { 8192 } else { scaled }
        } else if max_pos < 262_144 {
            chunk_cap * 2
        } else {
            chunk_cap
        }
    } else {
        chunk_cap
    }
}

const fn green_profile_to_ffi(profile: SmPartitionProfile) -> i32 {
    match profile {
        SmPartitionProfile::LightMixed => 1,
        SmPartitionProfile::HeavyMixed => 2,
        SmPartitionProfile::MegaPrefillMixed => 3,
        _ => 0,
    }
}

struct InProgressPrefill {
    guard: SlotGuard,
    req: LiveJobRequest,
    next_pos: usize,
    aligned_prefix_len: usize,
    snapshot_stops: Vec<(usize, u64, u64)>,
    next_snap_idx: usize,
    final_hash: u64,
    final_vision_digest: u64,
    cached_tokens: usize,
    restore_ms: f64,
    age_ticks: usize,
    is_warm_only: bool,
    orig_prefix_tokens: usize,
    warm_started: Option<Instant>,
    warm_ack: Option<tokio::sync::oneshot::Sender<WarmPrefixAck>>,
}

fn push_warm_dedup(pending_warm: &mut VecDeque<LiveWarmRequest>, incoming: LiveWarmRequest) {
    let mut kept = VecDeque::with_capacity(pending_warm.len() + 1);
    while let Some(old) = pending_warm.pop_front() {
        if old.tenant_id == incoming.tenant_id {
            if let Some(tx) = old.ack_tx {
                let _ = tx.send(WarmPrefixAck {
                    status: "superseded",
                    prefix_tokens: old.prompt_tokens.len(),
                    aligned_tokens: (old.prompt_tokens.len() / 64) * 64,
                    cached_tokens: 0,
                    cache_hit: false,
                    elapsed_ms: 0.0,
                });
            }
        } else {
            kept.push_back(old);
        }
    }
    kept.push_back(incoming);
    *pending_warm = kept;
}

fn run_gpu_worker_loop(
    engine: Arc<LiveGpuEngine>,
    cmd_rx: std_mpsc::Receiver<WorkerCommand>,
    counters: Arc<LiveSchedulerCounters>,
) {
    let _ = engine.pin_current_thread_to_gpu_numa();
    let mut pending_gen: VecDeque<LiveJobRequest> = VecDeque::new();
    let mut pending_warm: VecDeque<LiveWarmRequest> = VecDeque::new();
    let mut in_progress: Vec<InProgressPrefill> = Vec::new();
    let mut active: Vec<ActiveDecodeSlot> = Vec::new();
    let mut green_ctx = GreenCtxSchedulerBank::preallocate_for_sm_count(PRO6000_SM_COUNT);

    loop {
        counters.active_slots.store(active.len(), Ordering::Relaxed);
        counters
            .in_progress_prefill
            .store(in_progress.len(), Ordering::Relaxed);
        counters
            .waiting_interactive
            .store(pending_gen.len(), Ordering::Relaxed);
        counters
            .waiting_warm
            .store(pending_warm.len(), Ordering::Relaxed);
        if active.is_empty()
            && in_progress.is_empty()
            && pending_gen.is_empty()
            && pending_warm.is_empty()
        {
            match cmd_rx.recv() {
                Ok(WorkerCommand::Generate(req)) => pending_gen.push_back(req),
                Ok(WorkerCommand::WarmPrefix(w)) => push_warm_dedup(&mut pending_warm, w),
                Ok(WorkerCommand::ClearCache) => engine.clear_prefix_cache(),
                Err(_) => break,
            }
        }
        while let Ok(cmd) = cmd_rx.try_recv() {
            match cmd {
                WorkerCommand::Generate(req) => pending_gen.push_back(req),
                WorkerCommand::WarmPrefix(w) => push_warm_dedup(&mut pending_warm, w),
                WorkerCommand::ClearCache => engine.clear_prefix_cache(),
            }
        }

        active.retain(|a| !a.cancel.load(Ordering::Relaxed) && !a.tx.is_closed());
        in_progress.retain(|p| {
            if p.is_warm_only {
                p.warm_ack.as_ref().is_none_or(|tx| !tx.is_closed())
            } else {
                !p.req.cancel.load(Ordering::Relaxed) && !p.req.tx.is_closed()
            }
        });

        let admit_cap = 64usize;
        let mut admitted = 0usize;
        while !pending_gen.is_empty() && in_progress.len() < 64 && admitted < admit_cap {
            if pending_gen[0].cancel.load(Ordering::Relaxed) || pending_gen[0].tx.is_closed() {
                pending_gen.pop_front();
                continue;
            }
            if !active.is_empty() || !in_progress.is_empty() {
                let stats = engine.stats();
                if stats.total_kv_pages > 0 {
                    let needed_pages = (pending_gen[0].prompt_tokens.len() / 64) + 2;
                    let decode_reserve = (active.len() + in_progress.len()) * 4;
                    let usable_pages = (stats
                        .free_kv_pages
                        .saturating_add(stats.reclaimable_kv_pages))
                    .max(0) as usize;
                    if usable_pages < needed_pages + decode_reserve {
                        break;
                    }
                }
            }
            let Some(guard) = engine.acquire_slot_guard() else {
                break;
            };
            let mut req = pending_gen.pop_front().expect("non-empty pending_gen");
            admitted += 1;
            counters.total_admitted.fetch_add(1, Ordering::Relaxed);
            let slot = guard.slot();
            let prompt_len = req.prompt_tokens.len();
            let aligned_prefix_len = (prompt_len.saturating_sub(1) / 64) * 64;

            let t_restore = Instant::now();
            let mut cached_tokens = 0usize;
            let mut snapshot_stops: Vec<(usize, u64, u64)> = Vec::new();
            let cache_enabled = req.allow_cache && engine.prefix_cache_mode() != PrefixCacheMode::Off;
            let (final_hash, final_vision_digest) = if cache_enabled {
                let (rolling, end_h, end_vd) = req.precomputed_hashes.take().unwrap_or_else(|| {
                    rolling_tenant_prefix_hashes_64_vision_with_end(
                        &req.tenant_id,
                        &req.prompt_tokens,
                        &req.img_positions,
                        &req.img_embeds_bf16,
                    )
                });
                if aligned_prefix_len >= 64 {
                    let restored =
                        engine.restore_longest_prefix(slot, &rolling, &req.prompt_tokens);
                    if restored > 0 && restored < prompt_len {
                        cached_tokens = restored;
                    }
                    for &(plen, h, vd) in &rolling {
                        if plen <= cached_tokens || plen >= prompt_len {
                            continue;
                        }
                        if plen == aligned_prefix_len || should_snapshot_prefix_boundary(plen) {
                            snapshot_stops.push((plen, h, vd));
                        }
                    }
                }
                (end_h, end_vd)
            } else {
                (0, 0)
            };
            let restore_ms = t_restore.elapsed().as_secs_f64() * 1000.0;

            in_progress.push(InProgressPrefill {
                guard,
                req,
                next_pos: cached_tokens,
                aligned_prefix_len,
                snapshot_stops,
                next_snap_idx: 0,
                final_hash,
                final_vision_digest,
                cached_tokens,
                restore_ms,
                age_ticks: 0,
                is_warm_only: false,
                orig_prefix_tokens: 0,
                warm_started: None,
                warm_ack: None,
            });
        }

        // Admit background WebSocket prefix-warm jobs into the chunked prefill pipeline so they
        // yield to live requests and overlap via Green Context instead of blocking the GPU.
        if pending_gen.is_empty() && !pending_warm.is_empty() && in_progress.len() < 64 {
            let warm_tenant_busy = pending_warm
                .front()
                .is_some_and(|w| in_progress.iter().any(|p| p.is_warm_only && p.req.tenant_id == w.tenant_id));
            if !warm_tenant_busy {
                let warm = pending_warm.pop_front().expect("non-empty pending_warm");
                let orig_len = warm.prompt_tokens.len();
                let aligned = (orig_len / 64) * 64;
                if engine.prefix_cache_mode() == PrefixCacheMode::Off {
                    if let Some(tx) = warm.ack_tx {
                        let _ = tx.send(WarmPrefixAck {
                            status: "skipped_disabled",
                            prefix_tokens: orig_len,
                            aligned_tokens: aligned,
                            cached_tokens: 0,
                            cache_hit: false,
                            elapsed_ms: 0.0,
                        });
                    }
                } else if aligned < 64 {
                    if let Some(tx) = warm.ack_tx {
                        let _ = tx.send(WarmPrefixAck {
                            status: "skipped_too_short",
                            prefix_tokens: orig_len,
                            aligned_tokens: 0,
                            cached_tokens: 0,
                            cache_hit: false,
                            elapsed_ms: 0.0,
                        });
                    }
                } else {
                    let has_room = if active.is_empty() && in_progress.is_empty() {
                        true
                    } else {
                        let stats = engine.stats();
                        if stats.total_kv_pages > 0 {
                            let needed_pages = (aligned / 64) + 2;
                            let decode_reserve = (active.len() + in_progress.len()) * 4 + 16;
                            let usable_pages = (stats
                                .free_kv_pages
                                .saturating_add(stats.reclaimable_kv_pages))
                            .max(0) as usize;
                            usable_pages >= needed_pages + decode_reserve
                        } else {
                            true
                        }
                    };
                    if !has_room {
                        pending_warm.push_front(warm);
                    } else if let Some(guard) = engine.acquire_slot_guard() {
                        let t_warm = Instant::now();
                        let slot = guard.slot();
                        let toks = warm.prompt_tokens[..aligned].to_vec();
                        let (rolling, end_h, end_vd) = warm
                            .precomputed_hashes
                            .filter(|(r, _, _)| r.last().is_some_and(|&(l, _, _)| l == aligned))
                            .unwrap_or_else(|| {
                                rolling_tenant_prefix_hashes_64_vision_with_end(
                                    &warm.tenant_id,
                                    &toks,
                                    &[],
                                    &[],
                                )
                            });
                        let exact = engine.restore_prefix(slot, end_h, end_vd, &toks);
                        let restored = if exact >= aligned {
                            exact
                        } else {
                            engine.restore_longest_prefix(slot, &rolling, &toks)
                        };
                        if restored >= aligned {
                            counters.total_warm_hits.fetch_add(1, Ordering::Relaxed);
                            if let Some(tx) = warm.ack_tx {
                                let _ = tx.send(WarmPrefixAck {
                                    status: "hit",
                                    prefix_tokens: orig_len,
                                    aligned_tokens: aligned,
                                    cached_tokens: restored,
                                    cache_hit: true,
                                    elapsed_ms: t_warm.elapsed().as_secs_f64() * 1000.0,
                                });
                            }
                            drop(guard);
                        } else {
                            counters.total_warm_misses.fetch_add(1, Ordering::Relaxed);
                            let mut snapshot_stops: Vec<(usize, u64, u64)> = Vec::new();
                            for &(plen, h, vd) in &rolling {
                                if plen <= restored || plen >= aligned {
                                    continue;
                                }
                                if should_snapshot_prefix_boundary(plen) {
                                    snapshot_stops.push((plen, h, vd));
                                }
                            }
                            let (dummy_tx, _) = tokio_mpsc::unbounded_channel();
                            in_progress.push(InProgressPrefill {
                                guard,
                                req: LiveJobRequest {
                                    prompt_tokens: toks,
                                    img_positions: Vec::new(),
                                    img_embeds_bf16: Vec::new(),
                                    tenant_id: warm.tenant_id,
                                    allow_cache: true,
                                    precomputed_hashes: None,
                                    sampling: LiveSamplingParams {
                                        temperature: 0.0,
                                        top_p: 1.0,
                                        min_p: 0.005,
                                        seed: 42,
                                    },
                                    max_tokens: 0,
                                    enable_mtp: false,
                                    cancel: Arc::new(AtomicBool::new(false)),
                                    tx: dummy_tx,
                                },
                                next_pos: restored,
                                aligned_prefix_len: aligned,
                                snapshot_stops,
                                next_snap_idx: 0,
                                final_hash: end_h,
                                final_vision_digest: end_vd,
                                cached_tokens: restored,
                                restore_ms: t_warm.elapsed().as_secs_f64() * 1000.0,
                                age_ticks: 0,
                                is_warm_only: true,
                                orig_prefix_tokens: orig_len,
                                warm_started: Some(t_warm),
                                warm_ack: warm.ack_tx,
                            });
                        }
                    } else {
                        pending_warm.push_front(warm);
                    }
                }
            }
        }

        let max_rem_prefill = in_progress
            .iter()
            .map(|pf| pf.req.prompt_tokens.len().saturating_sub(pf.next_pos))
            .max()
            .unwrap_or(0);
        let max_cur_pos = in_progress.iter().map(|pf| pf.next_pos).max().unwrap_or(0);
        let chunk_cap =
            adaptive_prefill_chunk_cap_at_pos(active.len(), max_rem_prefill, max_cur_pos);
        let tick_budget = adaptive_prefill_tick_budget_at_pos(active.len(), chunk_cap, max_cur_pos);
        for pf in &mut in_progress {
            pf.age_ticks = pf.age_ticks.saturating_add(1);
        }
        let mut prefill_toks_this_tick = 0usize;
        let mut overlap_decoded_this_tick = false;
        if in_progress.is_empty() || active.is_empty() {
            let _ = engine.set_green_profile(0);
        }
        while prefill_toks_this_tick < tick_budget && !in_progress.is_empty() {
            let best_idx = in_progress
                .iter()
                .enumerate()
                .min_by_key(|(_, pf)| {
                    let rem = pf.req.prompt_tokens.len().saturating_sub(pf.next_pos);
                    (
                        usize::from(pf.is_warm_only),
                        rem.saturating_sub(pf.age_ticks.saturating_mul(256)),
                    )
                })
                .map(|(idx, _)| idx)
                .unwrap_or(0);
            let mut pf = in_progress.swap_remove(best_idx);
            if pf.is_warm_only {
                if pf.warm_ack.as_ref().is_some_and(|tx| tx.is_closed()) {
                    continue;
                }
            } else if pf.req.cancel.load(Ordering::Relaxed) || pf.req.tx.is_closed() {
                continue;
            }
            let slot = pf.guard.slot();
            let prompt_len = pf.req.prompt_tokens.len();
            let rem_prefill = prompt_len.saturating_sub(pf.next_pos);
            let rem_budget = tick_budget
                .saturating_sub(prefill_toks_this_tick)
                .clamp(1, chunk_cap);
            let next_stop = pf.snapshot_stops.get(pf.next_snap_idx).copied();
            let target_end = if let Some((stop_len, _, _)) = next_stop
                && stop_len > pf.next_pos
                && stop_len < prompt_len
            {
                (pf.next_pos + rem_budget).min(stop_len)
            } else {
                (pf.next_pos + rem_budget).min(prompt_len)
            };
            let is_final = target_end == prompt_len;
            let sample_last = is_final && !pf.is_warm_only;
            let vision_batch = if pf.req.img_positions.is_empty() {
                None
            } else {
                Some(VisionPrefillBatch {
                    img_positions: &pf.req.img_positions,
                    img_embeds_bf16: &pf.req.img_embeds_bf16,
                })
            };

            let dispatch_mode = green_ctx.decide(OverlapDecisionInputs {
                active_decode_slots: active.len(),
                prefill_tokens: rem_prefill,
                has_vision_vit: !pf.req.img_positions.is_empty(),
                is_bw_bound_prefill_moe: false,
                kernel_has_spinlock: false,
            });
            let use_green_overlap = engine.green_ctx_ready()
                && active.len() == 1
                && rem_prefill >= PREFILL_INTERLEAVE_CHUNK
                && matches!(dispatch_mode, MixedDispatchMode::GreenContextOverlap(_));

            let pf_result = if use_green_overlap {
                let MixedDispatchMode::GreenContextOverlap(profile) = dispatch_mode else {
                    unreachable!()
                };
                let _ = engine.set_green_profile(green_profile_to_ffi(profile));
                let pf_done = AtomicBool::new(false);
                let mut dec_finished = false;
                let res = std::thread::scope(|s| {
                    let pf_tokens = &pf.req.prompt_tokens;
                    let pf_range = pf.next_pos..target_end;
                    let pf_sampling = pf.req.sampling;
                    let pf_done_ref = &pf_done;
                    let engine_ref = &engine;
                    let pf_handle = s.spawn(move || {
                        let r = engine_ref.prefill_chunk(
                            slot,
                            pf_tokens,
                            pf_range,
                            vision_batch,
                            sample_last,
                            pf_sampling,
                        );
                        pf_done_ref.store(true, Ordering::Release);
                        r
                    });
                    while !pf_done.load(Ordering::Acquire) && !dec_finished {
                        let item = &mut active[0];
                        if item.cancel.load(Ordering::Relaxed) || item.tx.is_closed() {
                            dec_finished = true;
                            break;
                        }
                        let gen_step = item.emitted as u64;
                        let step_sampling = item.step_sampling(gen_step);
                        if item.loop_escape_steps > 0 {
                            item.loop_escape_steps -= 1;
                        }
                        match engine.decode_step(item.guard.slot(), item.last_tok, step_sampling) {
                            Ok(tok) => {
                                overlap_decoded_this_tick = true;
                                let prev_tok = item.last_tok;
                                if item.allow_cache {
                                    item.slot_tokens.push(prev_tok);
                                    item.running_hash = fnv_mix_u32(item.running_hash, prev_tok);
                                    if item.slot_tokens.len() >= 1024
                                        && item.slot_tokens.len().is_multiple_of(1024)
                                    {
                                        let _ = engine.snapshot_prefix_on(
                                            item.guard.slot(),
                                            item.running_hash,
                                            item.vision_digest,
                                            &item.slot_tokens,
                                            true,
                                        );
                                    }
                                }
                                item.last_tok = tok;
                                item.emitted += 1;
                                let loop_action = item.loop_guard.push(tok);
                                if loop_action == LoopAction::SoftBreak {
                                    item.enable_mtp = false;
                                    item.loop_escape_steps = 8;
                                } else if loop_action == LoopAction::HardStop {
                                    let _ = item.tx.send(LiveJobEvent::Stopped);
                                    dec_finished = true;
                                    break;
                                }
                                if item.tx.send(LiveJobEvent::Token(tok)).is_err()
                                    || tok == EOS_TOKEN_ID
                                    || item.emitted >= item.max_tokens
                                {
                                    let _ = item.tx.send(LiveJobEvent::Done);
                                    dec_finished = true;
                                    break;
                                }
                            }
                            Err(err) => {
                                let _ = item.tx.send(LiveJobEvent::Error(err.to_string()));
                                dec_finished = true;
                                break;
                            }
                        }
                    }
                    pf_handle
                        .join()
                        .unwrap_or_else(|_| Err(anyhow::anyhow!("prefill overlap thread panicked")))
                });
                if dec_finished {
                    active.clear();
                }
                res
            } else {
                let _ = engine.set_green_profile(0);
                engine.prefill_chunk(
                    slot,
                    &pf.req.prompt_tokens,
                    pf.next_pos..target_end,
                    vision_batch,
                    sample_last,
                    pf.req.sampling,
                )
            };

            match pf_result {
                Ok(tok) => {
                    prefill_toks_this_tick += target_end - pf.next_pos;
                    pf.next_pos = target_end;
                    if let Some((stop_len, h, vd)) = next_stop
                        && pf.next_pos == stop_len
                    {
                        let _ = engine.snapshot_prefix_on(
                            slot,
                            h,
                            vd,
                            &pf.req.prompt_tokens[..stop_len],
                            false,
                        );
                        pf.next_snap_idx += 1;
                    }
                    let _ = pf.aligned_prefix_len;
                    if is_final {
                        if pf.is_warm_only {
                            let _ = engine.snapshot_prefix_with_mode(
                                slot,
                                pf.final_hash,
                                pf.final_vision_digest,
                                &pf.req.prompt_tokens,
                                2,
                            );
                            if let Some(tx) = pf.warm_ack.take() {
                                let elapsed_ms = pf
                                    .warm_started
                                    .map(|t| t.elapsed().as_secs_f64() * 1000.0)
                                    .unwrap_or(pf.restore_ms);
                                let _ = tx.send(WarmPrefixAck {
                                    status: "cached",
                                    prefix_tokens: pf.orig_prefix_tokens,
                                    aligned_tokens: prompt_len,
                                    cached_tokens: pf.cached_tokens,
                                    cache_hit: pf.cached_tokens > 0,
                                    elapsed_ms,
                                });
                            }
                        } else {
                            let _ = pf.req.tx.send(LiveJobEvent::PrefillReady {
                                cached_tokens: pf.cached_tokens,
                                restore_ms: pf.restore_ms,
                            });
                            if pf.req.tx.send(LiveJobEvent::Token(tok)).is_err()
                                || tok == EOS_TOKEN_ID
                                || pf.req.max_tokens <= 1
                            {
                                let _ = pf.req.tx.send(LiveJobEvent::Done);
                            } else {
                                let mut loop_guard = LiveLoopGuard::new();
                                let _ = loop_guard.push(tok);
                                let slot_tokens = if pf.req.allow_cache
                                    && engine.prefix_cache_mode() != PrefixCacheMode::Off
                                {
                                    pf.req.prompt_tokens
                                } else {
                                    Vec::new()
                                };
                                let allow_cache = pf.req.allow_cache
                                    && engine.prefix_cache_mode() != PrefixCacheMode::Off;
                                active.push(ActiveDecodeSlot {
                                    guard: pf.guard,
                                    last_tok: tok,
                                    emitted: 1,
                                    max_tokens: pf.req.max_tokens,
                                    sampling: pf.req.sampling,
                                    enable_mtp: pf.req.enable_mtp,
                                    loop_guard,
                                    loop_escape_steps: 0,
                                    slot_tokens,
                                    running_hash: pf.final_hash,
                                    vision_digest: pf.final_vision_digest,
                                    allow_cache,
                                    cancel: pf.req.cancel,
                                    tx: pf.req.tx,
                                });
                            }
                        }
                    } else {
                        in_progress.push(pf);
                    }
                }
                Err(err) => {
                    if pf.is_warm_only {
                        if let Some(tx) = pf.warm_ack.take() {
                            let _ = tx.send(WarmPrefixAck {
                                status: "error",
                                prefix_tokens: pf.orig_prefix_tokens,
                                aligned_tokens: prompt_len,
                                cached_tokens: pf.cached_tokens,
                                cache_hit: false,
                                elapsed_ms: pf
                                    .warm_started
                                    .map(|t| t.elapsed().as_secs_f64() * 1000.0)
                                    .unwrap_or(0.0),
                            });
                        }
                    } else {
                        let _ = pf.req.tx.send(LiveJobEvent::Error(err.to_string()));
                    }
                }
            }
        }

        if active.is_empty() || overlap_decoded_this_tick {
            continue;
        }
        let _ = engine.set_green_profile(0);

        if active.len() == 1 {
            let item = &mut active[0];
            if item.cancel.load(Ordering::Relaxed) || item.tx.is_closed() {
                active.clear();
                continue;
            }
            let gen_step = item.emitted as u64;
            let rem_extra = item
                .max_tokens
                .saturating_sub(item.emitted)
                .saturating_sub(1)
                .min(5);
            let res = if item.enable_mtp && item.loop_escape_steps == 0 && rem_extra > 0 {
                engine.decode_mtp_step_buf(
                    item.guard.slot(),
                    item.last_tok,
                    rem_extra,
                    gen_step,
                    item.sampling,
                )
            } else {
                let step_sampling = item.step_sampling(gen_step);
                if item.loop_escape_steps > 0 {
                    item.loop_escape_steps -= 1;
                }
                engine
                    .decode_step(item.guard.slot(), item.last_tok, step_sampling)
                    .map(|t| ([t, 0, 0, 0, 0, 0], 1usize))
            };
            match res {
                Ok((toks, step_len)) => {
                    let mut finished = false;
                    for (tok_i, &tok) in toks[..step_len].iter().enumerate() {
                        let prev_tok = item.last_tok;
                        if item.allow_cache {
                            item.slot_tokens.push(prev_tok);
                            item.running_hash = fnv_mix_u32(item.running_hash, prev_tok);
                            if tok_i + 1 == step_len
                                && item.slot_tokens.len() >= 1024
                                && item.slot_tokens.len().is_multiple_of(1024)
                            {
                                let _ = engine.snapshot_prefix_on(
                                    item.guard.slot(),
                                    item.running_hash,
                                    item.vision_digest,
                                    &item.slot_tokens,
                                    true,
                                );
                            }
                        }
                        item.last_tok = tok;
                        item.emitted += 1;
                        let loop_action = item.loop_guard.push(tok);
                        if loop_action == LoopAction::SoftBreak {
                            item.enable_mtp = false;
                            item.loop_escape_steps = 8;
                        } else if loop_action == LoopAction::HardStop {
                            let _ = item.tx.send(LiveJobEvent::Stopped);
                            counters.total_completed.fetch_add(1, Ordering::Relaxed);
                            finished = true;
                            break;
                        }
                        if item.tx.send(LiveJobEvent::Token(tok)).is_err()
                            || tok == EOS_TOKEN_ID
                            || item.emitted >= item.max_tokens
                        {
                            let _ = item.tx.send(LiveJobEvent::Done);
                            counters.total_completed.fetch_add(1, Ordering::Relaxed);
                            finished = true;
                            break;
                        }
                    }
                    if finished {
                        active.clear();
                    }
                }
                Err(err) => {
                    let _ = item.tx.send(LiveJobEvent::Error(err.to_string()));
                    active.clear();
                }
            }
        } else {
            let slots: Vec<usize> = active.iter().map(|a| a.guard.slot()).collect();
            let last_toks: Vec<u32> = active.iter().map(|a| a.last_tok).collect();
            let samplings: Vec<LiveSamplingParams> = active
                .iter()
                .map(|a| a.step_sampling(a.emitted as u64))
                .collect();
            match engine.decode_batch_step(&slots, &last_toks, &samplings) {
                Ok(next_toks) => {
                    let mut keep = Vec::with_capacity(active.len());
                    for (mut item, tok) in active.drain(..).zip(next_toks) {
                        if item.cancel.load(Ordering::Relaxed) || item.tx.is_closed() {
                            continue;
                        }
                        if item.loop_escape_steps > 0 {
                            item.loop_escape_steps -= 1;
                        }
                        if item.allow_cache {
                            item.slot_tokens.push(item.last_tok);
                            item.running_hash = fnv_mix_u32(item.running_hash, item.last_tok);
                        }
                        item.last_tok = tok;
                        item.emitted += 1;
                        let loop_action = item.loop_guard.push(tok);
                        if loop_action == LoopAction::SoftBreak {
                            item.enable_mtp = false;
                            item.loop_escape_steps = 8;
                        } else if loop_action == LoopAction::HardStop {
                            let _ = item.tx.send(LiveJobEvent::Stopped);
                            continue;
                        }
                        if item.tx.send(LiveJobEvent::Token(tok)).is_err()
                            || tok == EOS_TOKEN_ID
                            || item.emitted >= item.max_tokens
                        {
                            let _ = item.tx.send(LiveJobEvent::Done);
                        } else {
                            keep.push(item);
                        }
                    }
                    active = keep;
                }
                Err(err) => {
                    let msg = err.to_string();
                    for item in active.drain(..) {
                        let _ = item.tx.send(LiveJobEvent::Error(msg.clone()));
                    }
                }
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiToolFunction {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: OpenAiToolFunction,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MistralStreamChunk {
    None,
    Reasoning(String),
    Content(String),
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
    },
    ToolCallArgsDelta {
        index: usize,
        delta: String,
    },
    Done,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MistralParsedOutput {
    pub reasoning_content: Option<String>,
    pub content: Option<String>,
    pub tool_calls: Vec<OpenAiToolCall>,
    pub finish_reason: String,
    pub reasoning_tokens: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserState {
    Normal,
    InThink,
    InToolName,
    InToolCallId,
    InToolArgs,
}

static TOOL_CALL_SEQ: AtomicU64 = AtomicU64::new(1);

fn next_tool_call_id(idx: usize) -> String {
    let seq = TOOL_CALL_SEQ.fetch_add(1, Ordering::Relaxed);
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    format!("call_nc_{ts:x}_{seq}_{idx}")
}

#[derive(Debug, Default)]
struct PendingTool {
    name: String,
    call_id: String,
    args: String,
    started: bool,
}

pub struct MistralV15OutputParser {
    state: ParserState,
    reasoning: String,
    content: String,
    tools: Vec<PendingTool>,
    hit_eos: bool,
    hit_stop: bool,
    reasoning_tokens: usize,
}

impl Default for MistralV15OutputParser {
    fn default() -> Self {
        Self::new()
    }
}

impl MistralV15OutputParser {
    pub fn new() -> Self {
        Self {
            state: ParserState::Normal,
            reasoning: String::new(),
            content: String::new(),
            tools: Vec::new(),
            hit_eos: false,
            hit_stop: false,
            reasoning_tokens: 0,
        }
    }

    pub fn mark_stopped(&mut self) {
        self.hit_stop = true;
    }

    pub fn reasoning_tokens(&self) -> usize {
        self.reasoning_tokens
    }

    pub fn push_flushed_tail(&mut self, piece: &str) -> MistralStreamChunk {
        if piece.is_empty() {
            return MistralStreamChunk::None;
        }
        match self.state {
            ParserState::InThink => {
                self.reasoning.push_str(piece);
                MistralStreamChunk::Reasoning(piece.to_string())
            }
            ParserState::Normal => {
                self.content.push_str(piece);
                MistralStreamChunk::Content(piece.to_string())
            }
            ParserState::InToolName => {
                if let Some(t) = self.tools.last_mut() {
                    t.name.push_str(piece);
                }
                MistralStreamChunk::None
            }
            ParserState::InToolCallId => {
                if let Some(t) = self.tools.last_mut() {
                    t.call_id.push_str(piece);
                }
                MistralStreamChunk::None
            }
            ParserState::InToolArgs => {
                let idx = self.tools.len().saturating_sub(1);
                if let Some(t) = self.tools.last_mut() {
                    t.args.push_str(piece);
                    if !t.name.trim().is_empty() && !t.name.trim().starts_with('[') {
                        return MistralStreamChunk::ToolCallArgsDelta {
                            index: idx,
                            delta: piece.to_string(),
                        };
                    }
                }
                MistralStreamChunk::None
            }
        }
    }

    pub fn push_token(&mut self, token_id: u32, piece: &str) -> MistralStreamChunk {
        match token_id {
            EOS_TOKEN_ID => {
                self.hit_eos = true;
                MistralStreamChunk::Done
            }
            THINK_START_TOKEN_ID => {
                self.state = ParserState::InThink;
                MistralStreamChunk::None
            }
            THINK_END_TOKEN_ID => {
                self.state = ParserState::Normal;
                MistralStreamChunk::None
            }
            TOOL_CALLS_TOKEN_ID => {
                self.tools.push(PendingTool::default());
                self.state = ParserState::InToolName;
                MistralStreamChunk::None
            }
            CALL_ID_TOKEN_ID => {
                if self.tools.is_empty() {
                    self.tools.push(PendingTool::default());
                }
                self.state = ParserState::InToolCallId;
                MistralStreamChunk::None
            }
            ARGS_TOKEN_ID => {
                if self.tools.is_empty() {
                    self.tools.push(PendingTool::default());
                }
                self.state = ParserState::InToolArgs;
                let idx = self.tools.len() - 1;
                let t = &mut self.tools[idx];
                if t.started {
                    return MistralStreamChunk::None;
                }
                let name = t.name.trim().to_string();
                if name.is_empty() || name.starts_with('[') {
                    MistralStreamChunk::None
                } else {
                    t.call_id = next_tool_call_id(idx);
                    t.started = true;
                    MistralStreamChunk::ToolCallStart {
                        index: idx,
                        id: t.call_id.clone(),
                        name,
                    }
                }
            }
            id if id < 1000 => MistralStreamChunk::None,
            _ => match self.state {
                ParserState::InThink => {
                    self.reasoning_tokens += 1;
                    self.reasoning.push_str(piece);
                    if piece.is_empty() {
                        MistralStreamChunk::None
                    } else {
                        MistralStreamChunk::Reasoning(piece.to_string())
                    }
                }
                ParserState::Normal => {
                    self.content.push_str(piece);
                    if piece.is_empty() {
                        MistralStreamChunk::None
                    } else {
                        MistralStreamChunk::Content(piece.to_string())
                    }
                }
                ParserState::InToolName => {
                    if let Some(t) = self.tools.last_mut() {
                        t.name.push_str(piece);
                    }
                    MistralStreamChunk::None
                }
                ParserState::InToolCallId => {
                    if let Some(t) = self.tools.last_mut() {
                        t.call_id.push_str(piece);
                    }
                    MistralStreamChunk::None
                }
                ParserState::InToolArgs => {
                    let idx = self.tools.len().saturating_sub(1);
                    if let Some(t) = self.tools.last_mut() {
                        t.args.push_str(piece);
                        if !piece.is_empty() && !t.name.trim().is_empty() && !t.name.trim().starts_with('[') {
                            return MistralStreamChunk::ToolCallArgsDelta {
                                index: idx,
                                delta: piece.to_string(),
                            };
                        }
                    }
                    MistralStreamChunk::None
                }
            },
        }
    }

    pub fn finish(self) -> MistralParsedOutput {
        let mut tool_calls = Vec::new();
        for (idx, t) in self.tools.into_iter().enumerate() {
            let name = t.name.trim().to_string();
            let args = t.args.trim().to_string();
            if name.starts_with('[') && args.is_empty() {
                tool_calls.extend(parse_mistral_v15_tool_calls(&name));
            } else if !name.is_empty() {
                let id = if t.call_id.trim().is_empty() {
                    next_tool_call_id(idx)
                } else {
                    t.call_id.trim().to_string()
                };
                let arguments = if args.is_empty() {
                    "{}".to_string()
                } else {
                    args
                };
                tool_calls.push(OpenAiToolCall {
                    id,
                    kind: "function".to_string(),
                    function: OpenAiToolFunction { name, arguments },
                });
            }
        }
        let finish_reason = if !tool_calls.is_empty() {
            "tool_calls".to_string()
        } else if self.hit_eos || self.hit_stop {
            "stop".to_string()
        } else {
            "length".to_string()
        };
        MistralParsedOutput {
            reasoning_content: if self.reasoning.is_empty() {
                None
            } else {
                Some(self.reasoning)
            },
            content: if self.content.is_empty() && !tool_calls.is_empty() {
                None
            } else {
                Some(self.content)
            },
            tool_calls,
            finish_reason,
            reasoning_tokens: self.reasoning_tokens,
        }
    }
}

pub fn parse_mistral_v15_tool_calls(raw: &str) -> Vec<OpenAiToolCall> {
    let Ok(val) = serde_json::from_str::<Value>(raw.trim()) else {
        return Vec::new();
    };
    let Some(arr) = val.as_array() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (idx, item) in arr.iter().enumerate() {
        let Some(name) = item.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        let id = item
            .get("id")
            .and_then(|v| v.as_str())
            .map(ToString::to_string)
            .unwrap_or_else(|| next_tool_call_id(idx));
        let arguments = match item.get("arguments") {
            Some(Value::String(s)) => s.clone(),
            Some(other) => serde_json::to_string(other).unwrap_or_else(|_| "{}".to_string()),
            None => "{}".to_string(),
        };
        out.push(OpenAiToolCall {
            id,
            kind: "function".to_string(),
            function: OpenAiToolFunction {
                name: name.to_string(),
                arguments,
            },
        });
    }
    out
}

fn canonicalize_json_value(val: &Value) -> Value {
    match val {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut out = serde_json::Map::with_capacity(map.len());
            for k in keys {
                out.insert(k.clone(), canonicalize_json_value(&map[k]));
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(canonicalize_json_value).collect()),
        _ => val.clone(),
    }
}

fn serialize_tool_list_canonical(tool_list: &[Value]) -> Option<String> {
    if tool_list.is_empty() {
        return None;
    }
    let canon: Vec<Value> = tool_list.iter().map(canonicalize_json_value).collect();
    serde_json::to_string(&canon).ok()
}

fn serialize_tool_arguments(val: &Value) -> String {
    match val {
        Value::String(s) => s.clone(),
        other => serde_json::to_string(&canonicalize_json_value(other))
            .unwrap_or_else(|_| "{}".to_string()),
    }
}

pub fn extract_openai_text_content_cow(val: &Value) -> Cow<'_, str> {
    match val {
        Value::String(s) => Cow::Borrowed(s.as_str()),
        Value::Array(parts) => {
            let mut out = String::new();
            for p in parts {
                if let Some(txt) = p.get("text").and_then(|v| v.as_str()) {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(txt);
                }
            }
            Cow::Owned(out)
        }
        _ => Cow::Borrowed(""),
    }
}

pub fn extract_openai_text_content(val: &Value) -> String {
    extract_openai_text_content_cow(val).into_owned()
}

pub const fn adaptive_token_cache_bytes(total_ram_bytes: u64) -> usize {
    let min_b = 64 * 1024 * 1024u64;
    let max_b = 2 * 1024 * 1024 * 1024u64;
    let target = total_ram_bytes / 128;
    if target < min_b {
        min_b as usize
    } else if target > max_b {
        max_b as usize
    } else {
        target as usize
    }
}

fn detect_total_ram_bytes() -> u64 {
    #[cfg(unix)]
    unsafe {
        let pages = libc::sysconf(libc::_SC_PHYS_PAGES);
        let page_sz = libc::sysconf(libc::_SC_PAGE_SIZE);
        if pages > 0 && page_sz > 0 {
            return (pages as u64).saturating_mul(page_sz as u64);
        }
    }
    4 * 1024 * 1024 * 1024u64
}

pub struct TokenChunkCache {
    max_entries: usize,
    max_bytes: usize,
    total_bytes: usize,
    order: VecDeque<TokenChunkEntry>,
}

struct TokenChunkEntry {
    vocab_size: usize,
    hash: u64,
    text_bytes: Arc<[u8]>,
    tokens: Arc<[u32]>,
}

impl TokenChunkCache {
    pub fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            max_entries,
            max_bytes,
            total_bytes: 0,
            order: VecDeque::new(),
        }
    }

    pub fn get_arc(&self, vocab_size: usize, hash: u64, text: &[u8]) -> Option<Arc<[u32]>> {
        self.order
            .iter()
            .find(|e| e.vocab_size == vocab_size && e.hash == hash && e.text_bytes.as_ref() == text)
            .map(|e| Arc::clone(&e.tokens))
    }

    pub fn get(&mut self, vocab_size: usize, hash: u64, text: &[u8]) -> Option<Vec<u32>> {
        let pos = self.order.iter().position(|e| {
            e.vocab_size == vocab_size && e.hash == hash && e.text_bytes.as_ref() == text
        })?;
        let entry = self.order.remove(pos)?;
        let toks = entry.tokens.to_vec();
        self.order.push_back(entry);
        Some(toks)
    }

    pub fn get_longest_delimited_prefix_arc(
        &self,
        vocab_size: usize,
        text: &str,
        delim: &str,
    ) -> Option<(usize, Arc<[u32]>)> {
        let tbytes = text.as_bytes();
        let dbytes = delim.as_bytes();
        let mut best_entry: Option<&TokenChunkEntry> = None;
        let mut best_len = 0usize;
        for e in &self.order {
            if e.vocab_size != vocab_size || e.text_bytes.len() <= best_len {
                continue;
            }
            let plen = e.text_bytes.len();
            if plen + dbytes.len() < tbytes.len()
                && tbytes[..plen] == e.text_bytes[..]
                && tbytes[plen..plen + dbytes.len()] == dbytes[..]
                && e.text_bytes.last().is_some_and(|b| !b.is_ascii_whitespace())
                && tbytes[plen + dbytes.len()].is_ascii_alphanumeric()
            {
                best_entry = Some(e);
                best_len = plen;
            }
        }
        best_entry.map(|e| (e.text_bytes.len(), Arc::clone(&e.tokens)))
    }

    pub fn get_longest_delimited_prefix(
        &mut self,
        vocab_size: usize,
        text: &str,
        delim: &str,
    ) -> Option<(usize, Vec<u32>)> {
        let (len, toks) = self.get_longest_delimited_prefix_arc(vocab_size, text, delim)?;
        Some((len, toks.to_vec()))
    }

    pub fn insert_arc(&mut self, vocab_size: usize, hash: u64, text: &[u8], tokens: Arc<[u32]>) {
        let entry_bytes = text.len() + tokens.len() * std::mem::size_of::<u32>();
        if entry_bytes > self.max_bytes {
            return;
        }
        if let Some(pos) = self.order.iter().position(|e| {
            e.vocab_size == vocab_size && e.hash == hash && e.text_bytes.as_ref() == text
        }) {
            let old = self.order.remove(pos).expect("existing entry");
            self.total_bytes = self
                .total_bytes
                .saturating_sub(old.text_bytes.len() + old.tokens.len() * std::mem::size_of::<u32>());
        }
        while (self.order.len() >= self.max_entries || self.total_bytes + entry_bytes > self.max_bytes)
            && !self.order.is_empty()
        {
            if let Some(evicted) = self.order.pop_front() {
                self.total_bytes = self.total_bytes.saturating_sub(
                    evicted.text_bytes.len() + evicted.tokens.len() * std::mem::size_of::<u32>(),
                );
            }
        }
        self.total_bytes += entry_bytes;
        self.order.push_back(TokenChunkEntry {
            vocab_size,
            hash,
            text_bytes: Arc::from(text),
            tokens,
        });
    }

    pub fn insert(&mut self, vocab_size: usize, hash: u64, text: &[u8], tokens: Vec<u32>) {
        self.insert_arc(vocab_size, hash, text, Arc::from(tokens));
    }
}

static TOKEN_CHUNK_CACHE: LazyLock<RwLock<TokenChunkCache>> = LazyLock::new(|| {
    let max_bytes = adaptive_token_cache_bytes(detect_total_ram_bytes());
    let max_entries = (max_bytes / (256 * 1024)).clamp(32, 1024);
    RwLock::new(TokenChunkCache::new(max_entries, max_bytes))
});

fn token_chunk_cache_stats() -> (usize, usize, usize) {
    if let Ok(cache) = TOKEN_CHUNK_CACHE.read() {
        (cache.order.len(), cache.total_bytes, cache.max_bytes)
    } else {
        (0, 0, 0)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_mix_bytes(bytes: &[u8]) -> u64 {
    use std::arch::x86_64::*;
    unsafe {
        let mut acc = _mm256_set_epi64x(
            0x9e37_79b9_7f4a_7c15u64 as i64,
            0xbf58_476d_1ce4_e5b9u64 as i64,
            0x94d0_49bb_1331_11ebu64 as i64,
            0x517c_c1b7_2722_0a95u64 as i64,
        );
        let mul = _mm256_set1_epi32(0x85eb_ca6bu32 as i32);
        let mut chunks = bytes.chunks_exact(32);
        for c in &mut chunks {
            let v = _mm256_loadu_si256(c.as_ptr() as *const __m256i);
            acc = _mm256_xor_si256(acc, v);
            let rot = _mm256_or_si256(_mm256_slli_epi64(acc, 13), _mm256_srli_epi64(acc, 51));
            acc = _mm256_add_epi64(rot, _mm256_mul_epu32(acc, mul));
        }
        let mut lanes = [0u64; 4];
        _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc);
        let mut h = lanes[0] ^ lanes[1].rotate_left(17) ^ lanes[2].rotate_left(31) ^ lanes[3].rotate_left(47);
        h ^= bytes.len() as u64;
        let rem = chunks.remainder();
        if !rem.is_empty() {
            h ^= crate::ncbin_loader::fast_hash_bytes_portable(rem);
        }
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^= h >> 33;
        h
    }
}

pub fn fast_hash_bytes_runtime(bytes: &[u8]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if bytes.len() >= 256 && is_x86_feature_detected!("avx2") {
            return unsafe { avx2_mix_bytes(bytes) };
        }
    }
    crate::ncbin_loader::fast_hash_bytes_portable(bytes)
}

fn encode_cached_arc(tok: &TekkenTokenizer, text: &str) -> Arc<[u32]> {
    if text.len() < 256 || tok.vocab_size() < 10_000 {
        return Arc::from(tok.encode(text));
    }
    let h = fast_hash_bytes_runtime(text.as_bytes());
    let vsz = tok.vocab_size();
    if let Ok(cache) = TOKEN_CHUNK_CACHE.read() {
        if let Some(hit) = cache.get_arc(vsz, h, text.as_bytes()) {
            return hit;
        }
        if text.len() >= 4096
            && let Some((plen, prefix_toks)) =
                cache.get_longest_delimited_prefix_arc(vsz, text, "\n\n")
        {
            drop(cache);
            let rest = &text[plen..];
            let sep_end = plen + 2;
            let tail_sep = tok.encode(&text[plen..sep_end]);
            let tail = tok.encode(&text[sep_end..]);
            let mut combined =
                Vec::with_capacity(prefix_toks.len() + tail_sep.len() + tail.len());
            combined.extend_from_slice(&prefix_toks);
            combined.extend_from_slice(&tail_sep);
            combined.extend_from_slice(&tail);
            let arc: Arc<[u32]> = Arc::from(combined);
            if rest.len() > 256
                && let Ok(mut wcache) = TOKEN_CHUNK_CACHE.write()
            {
                wcache.insert_arc(vsz, h, text.as_bytes(), Arc::clone(&arc));
            }
            return arc;
        }
    }
    if text.len() >= 4096
        && let Some(idx) = text.rfind("\n\n")
        && idx >= 256
        && idx + 2 < text.len()
        && text.as_bytes()[idx - 1] != b' '
        && text.as_bytes()[idx - 1] != b'\t'
        && text.as_bytes()[idx - 1] != b'\n'
        && text.as_bytes()[idx - 1] != b'\r'
        && text.as_bytes()[idx + 2].is_ascii_alphanumeric()
    {
        let prefix_str = &text[..idx];
        let sep_str = &text[idx..idx + 2];
        let tail_str = &text[idx + 2..];
        let ph = fast_hash_bytes_runtime(prefix_str.as_bytes());
        let ptoks: Arc<[u32]> = Arc::from(tok.encode(prefix_str));
        let mut combined = Vec::with_capacity(ptoks.len() + tail_str.len() / 2 + 4);
        combined.extend_from_slice(&ptoks);
        combined.extend_from_slice(&tok.encode(sep_str));
        combined.extend_from_slice(&tok.encode(tail_str));
        let arc: Arc<[u32]> = Arc::from(combined);
        if let Ok(mut wcache) = TOKEN_CHUNK_CACHE.write() {
            wcache.insert_arc(vsz, ph, prefix_str.as_bytes(), ptoks);
            wcache.insert_arc(vsz, h, text.as_bytes(), Arc::clone(&arc));
        }
        return arc;
    }
    let arc: Arc<[u32]> = Arc::from(tok.encode(text));
    if let Ok(mut wcache) = TOKEN_CHUNK_CACHE.write() {
        wcache.insert_arc(vsz, h, text.as_bytes(), Arc::clone(&arc));
    }
    arc
}

fn encode_cached(tok: &TekkenTokenizer, text: &str) -> Arc<[u32]> {
    encode_cached_arc(tok, text)
}

pub fn render_openai_messages_mistral_v15(
    tok: &TekkenTokenizer,
    messages: &[Value],
    tools: Option<&[Value]>,
    reasoning_effort: ReasoningEffort,
    strip_trailing_inst_end: bool,
) -> Vec<u32> {
    let mut ids = Vec::with_capacity(512);
    ids.push(BOS_TOKEN_ID);

    let mut sys_parts: Vec<Cow<'_, str>> = Vec::new();
    let mut idx = 0usize;
    while idx < messages.len() {
        let role = messages[idx]
            .get("role")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if role != "system" && role != "developer" {
            break;
        }
        if let Some(cval) = messages[idx].get("content") {
            let text = extract_openai_text_content_cow(cval);
            if !text.is_empty() {
                sys_parts.push(text);
            }
        }
        idx += 1;
    }

    if !sys_parts.is_empty() {
        ids.push(SYSTEM_PROMPT_START_ID);
        if sys_parts.len() == 1 {
            ids.extend_from_slice(&encode_cached(tok, sys_parts[0].as_ref()));
        } else {
            let total_len: usize = sys_parts.iter().map(|s| s.len()).sum::<usize>()
                + sys_parts.len().saturating_sub(1) * 2;
            let mut joined = String::with_capacity(total_len);
            for (i, part) in sys_parts.iter().enumerate() {
                if i > 0 {
                    joined.push_str("\n\n");
                }
                joined.push_str(part.as_ref());
            }
            ids.extend_from_slice(&encode_cached(tok, &joined));
        }
        ids.push(SYSTEM_PROMPT_END_ID);
    }

    if let Some(tool_list) = tools
        && let Some(serialized) = serialize_tool_list_canonical(tool_list)
    {
        ids.push(AVAILABLE_TOOLS_START_ID);
        ids.extend_from_slice(&encode_cached(tok, &serialized));
        ids.push(AVAILABLE_TOOLS_END_ID);
    }

    if let Some(effort_str) = reasoning_effort.as_model_setting() {
        ids.push(MODEL_SETTINGS_START_ID);
        let pre = tok.reasoning_effort_tokens(reasoning_effort);
        if !pre.is_empty() {
            ids.extend_from_slice(pre);
        } else {
            let setting = format!(r#"{{"reasoning_effort": "{effort_str}"}}"#);
            ids.extend_from_slice(&tok.encode(&setting));
        }
        ids.push(MODEL_SETTINGS_END_ID);
    }

    for msg in &messages[idx..] {
        let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("user");
        let text = msg
            .get("content")
            .map(extract_openai_text_content_cow)
            .unwrap_or(Cow::Borrowed(""));
        match role {
            "user" => {
                ids.push(INST_START_TOKEN_ID);
                ids.extend_from_slice(&encode_cached(tok, text.as_ref()));
                ids.push(INST_END_TOKEN_ID);
            }
            "assistant" => {
                if let Some(rc) = msg.get("reasoning_content").and_then(|v| v.as_str())
                    && !rc.is_empty()
                {
                    ids.push(THINK_START_TOKEN_ID);
                    ids.extend_from_slice(&encode_cached(tok, rc));
                    ids.push(THINK_END_TOKEN_ID);
                }
                if !text.is_empty() {
                    ids.extend_from_slice(&encode_cached(tok, text.as_ref()));
                }
                if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) {
                    for tc in tcs {
                        ids.push(TOOL_CALLS_TOKEN_ID);
                        if let Some(name) = tc
                            .get("function")
                            .and_then(|f| f.get("name"))
                            .and_then(|v| v.as_str())
                        {
                            ids.extend_from_slice(&tok.encode(name));
                        }
                        ids.push(ARGS_TOKEN_ID);
                        if let Some(args_val) = tc.get("function").and_then(|f| f.get("arguments")) {
                            let args_str = serialize_tool_arguments(args_val);
                            ids.extend_from_slice(&encode_cached(tok, &args_str));
                        }
                    }
                }
                ids.push(EOS_TOKEN_ID);
            }
            "tool" => {
                ids.push(TOOL_RESULTS_START_ID);
                ids.extend_from_slice(&encode_cached(tok, text.as_ref()));
                ids.push(TOOL_RESULTS_END_ID);
            }
            "system" | "developer" => {
                if !text.is_empty() {
                    ids.push(SYSTEM_PROMPT_START_ID);
                    ids.extend_from_slice(&encode_cached(tok, text.as_ref()));
                    ids.push(SYSTEM_PROMPT_END_ID);
                }
            }
            _ => {
                ids.extend_from_slice(&encode_cached(tok, text.as_ref()));
            }
        }
    }

    if strip_trailing_inst_end && ids.last() == Some(&INST_END_TOKEN_ID) {
        ids.pop();
    }
    ids
}

pub fn extract_openai_image_urls(messages: &[Value]) -> Vec<String> {
    let mut urls = Vec::new();
    for msg in messages {
        let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("");
        if role != "user" {
            continue;
        }
        if let Some(parts) = msg.get("content").and_then(|v| v.as_array()) {
            for p in parts {
                let kind = p.get("type").and_then(|v| v.as_str()).unwrap_or("");
                if kind == "image_url"
                    && let Some(u) = p
                        .get("image_url")
                        .and_then(|iu| iu.get("url").or(Some(iu)))
                        .and_then(|v| v.as_str())
                {
                    urls.push(u.to_string());
                }
            }
        }
    }
    urls
}

pub fn render_multimodal_tokens_mistral_v15(
    tok: &TekkenTokenizer,
    messages: &[Value],
    tools: Option<&[Value]>,
    reasoning_effort: ReasoningEffort,
    image_spans: &[VisionImageSpan],
) -> (Vec<u32>, Vec<usize>) {
    if image_spans.is_empty() {
        return (
            render_openai_messages_mistral_v15(tok, messages, tools, reasoning_effort, false),
            Vec::new(),
        );
    }

    let mut ids = Vec::with_capacity(1024);
    let mut img_positions = Vec::new();
    let mut span_idx = 0usize;
    ids.push(BOS_TOKEN_ID);

    let mut sys_parts = Vec::new();
    let mut idx = 0usize;
    while idx < messages.len() {
        let role = messages[idx]
            .get("role")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if role != "system" && role != "developer" {
            break;
        }
        let text = messages[idx]
            .get("content")
            .map(extract_openai_text_content)
            .unwrap_or_default();
        if !text.is_empty() {
            sys_parts.push(text);
        }
        idx += 1;
    }

    if !sys_parts.is_empty() {
        ids.push(SYSTEM_PROMPT_START_ID);
        ids.extend_from_slice(&encode_cached(tok, &sys_parts.join("\n\n")));
        ids.push(SYSTEM_PROMPT_END_ID);
    }
    if let Some(tool_list) = tools
        && let Some(serialized) = serialize_tool_list_canonical(tool_list)
    {
        ids.push(AVAILABLE_TOOLS_START_ID);
        ids.extend_from_slice(&encode_cached(tok, &serialized));
        ids.push(AVAILABLE_TOOLS_END_ID);
    }
    if let Some(effort_str) = reasoning_effort.as_model_setting() {
        ids.push(MODEL_SETTINGS_START_ID);
        let pre = tok.reasoning_effort_tokens(reasoning_effort);
        if !pre.is_empty() {
            ids.extend_from_slice(pre);
        } else {
            let setting = format!(r#"{{"reasoning_effort": "{effort_str}"}}"#);
            ids.extend_from_slice(&tok.encode(&setting));
        }
        ids.push(MODEL_SETTINGS_END_ID);
    }

    for msg in &messages[idx..] {
        let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("user");
        match role {
            "user" => {
                ids.push(INST_START_TOKEN_ID);
                if let Some(parts) = msg.get("content").and_then(|v| v.as_array()) {
                    for p in parts {
                        let kind = p.get("type").and_then(|v| v.as_str()).unwrap_or("");
                        if kind == "image_url" && span_idx < image_spans.len() {
                            let sp = image_spans[span_idx];
                            span_idx += 1;
                            for r in 0..sp.merged_h {
                                for _ in 0..sp.merged_w {
                                    img_positions.push(ids.len());
                                    ids.push(IMG_TOKEN_ID);
                                }
                                if r + 1 < sp.merged_h {
                                    ids.push(IMG_BREAK_TOKEN_ID);
                                } else {
                                    ids.push(IMG_END_TOKEN_ID);
                                }
                            }
                        } else if let Some(txt) = p.get("text").and_then(|v| v.as_str()) {
                            ids.extend_from_slice(&encode_cached(tok, txt));
                        }
                    }
                } else {
                    let text = msg
                        .get("content")
                        .map(extract_openai_text_content)
                        .unwrap_or_default();
                    ids.extend_from_slice(&encode_cached(tok, &text));
                }
                ids.push(INST_END_TOKEN_ID);
            }
            "assistant" => {
                if let Some(rc) = msg.get("reasoning_content").and_then(|v| v.as_str())
                    && !rc.is_empty()
                {
                    ids.push(THINK_START_TOKEN_ID);
                    ids.extend_from_slice(&encode_cached(tok, rc));
                    ids.push(THINK_END_TOKEN_ID);
                }
                let text = msg
                    .get("content")
                    .map(extract_openai_text_content)
                    .unwrap_or_default();
                if !text.is_empty() {
                    ids.extend_from_slice(&encode_cached(tok, &text));
                }
                if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) {
                    for tc in tcs {
                        ids.push(TOOL_CALLS_TOKEN_ID);
                        if let Some(name) = tc
                            .get("function")
                            .and_then(|f| f.get("name"))
                            .and_then(|v| v.as_str())
                        {
                            ids.extend_from_slice(&tok.encode(name));
                        }
                        ids.push(ARGS_TOKEN_ID);
                        if let Some(args_val) = tc.get("function").and_then(|f| f.get("arguments")) {
                            let args_str = serialize_tool_arguments(args_val);
                            ids.extend_from_slice(&encode_cached(tok, &args_str));
                        }
                    }
                }
                ids.push(EOS_TOKEN_ID);
            }
            "tool" => {
                ids.push(TOOL_RESULTS_START_ID);
                let text = msg
                    .get("content")
                    .map(extract_openai_text_content)
                    .unwrap_or_default();
                ids.extend_from_slice(&encode_cached(tok, &text));
                ids.push(TOOL_RESULTS_END_ID);
            }
            "system" | "developer" => {
                let text = msg
                    .get("content")
                    .map(extract_openai_text_content)
                    .unwrap_or_default();
                if !text.is_empty() {
                    ids.push(SYSTEM_PROMPT_START_ID);
                    ids.extend_from_slice(&encode_cached(tok, &text));
                    ids.push(SYSTEM_PROMPT_END_ID);
                }
            }
            _ => {
                let text = msg
                    .get("content")
                    .map(extract_openai_text_content)
                    .unwrap_or_default();
                ids.extend_from_slice(&encode_cached(tok, &text));
            }
        }
    }
    (ids, img_positions)
}

#[inline]
pub fn hash_prefix_tokens(tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &t in tokens {
        h = fnv_mix_u32(h, t);
    }
    h
}

#[inline]
pub fn hash_tenant_prefix(tenant_id: &str, tokens: &[u32]) -> u64 {
    let mut h: u64 = fast_hash_bytes_runtime(tenant_id.as_bytes());
    h = fnv_mix_u64(h, 0xff);
    for &t in tokens {
        h = fnv_mix_u32(h, t);
    }
    h
}

#[inline]
fn fnv_mix_u32(h: u64, v: u32) -> u64 {
    (h ^ u64::from(v))
        .wrapping_mul(0x517c_c1b7_2722_0a95)
        .rotate_left(27)
}

#[inline]
fn fnv_mix_u64(h: u64, v: u64) -> u64 {
    (h ^ v)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .rotate_left(31)
}

fn hash_vision_embed_slice(embed: &[u16]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for chunk in embed.chunks_exact(4) {
        let word = u64::from(chunk[0])
            | (u64::from(chunk[1]) << 16)
            | (u64::from(chunk[2]) << 32)
            | (u64::from(chunk[3]) << 48);
        h = fnv_mix_u64(h, word);
    }
    let rem = embed.chunks_exact(4).remainder();
    if !rem.is_empty() {
        let mut word = 0u64;
        for (i, &v) in rem.iter().enumerate() {
            word |= u64::from(v) << (i * 16);
        }
        h = fnv_mix_u64(h, word);
    }
    h
}

pub fn rolling_tenant_prefix_hashes_64(tenant_id: &str, tokens: &[u32]) -> Vec<(usize, u64)> {
    let mut out = Vec::with_capacity(tokens.len() / 64);
    let mut h: u64 = fast_hash_bytes_runtime(tenant_id.as_bytes());
    h = fnv_mix_u64(h, 0xff);
    for (idx, &t) in tokens.iter().enumerate() {
        h = fnv_mix_u32(h, t);
        let len = idx + 1;
        if len.is_multiple_of(64) {
            out.push((len, h));
        }
    }
    out
}

pub fn rolling_tenant_prefix_hashes_64_vision(
    tenant_id: &str,
    tokens: &[u32],
    img_positions: &[usize],
    img_embeds_bf16: &[u16],
) -> Vec<(usize, u64, u64)> {
    rolling_tenant_prefix_hashes_64_vision_with_end(
        tenant_id,
        tokens,
        img_positions,
        img_embeds_bf16,
    )
    .0
}

pub fn rolling_tenant_prefix_hashes_64_vision_with_end(
    tenant_id: &str,
    tokens: &[u32],
    img_positions: &[usize],
    img_embeds_bf16: &[u16],
) -> PrecomputedPrefixHashes {
    let mut out = Vec::with_capacity(tokens.len() / 64);
    let mut h: u64 = fast_hash_bytes_runtime(tenant_id.as_bytes());
    h = fnv_mix_u64(h, 0xff);

    let mut vd: u64 = 0;
    let mut img_cursor = 0usize;
    let embed_dim = 3072usize;

    for (idx, &t) in tokens.iter().enumerate() {
        h = fnv_mix_u32(h, t);
        while img_cursor < img_positions.len() && img_positions[img_cursor] < idx {
            img_cursor += 1;
        }
        if img_cursor < img_positions.len() && img_positions[img_cursor] == idx {
            let start = img_cursor.saturating_mul(embed_dim);
            let end = start.saturating_add(embed_dim).min(img_embeds_bf16.len());
            let tag = if start < end {
                hash_vision_embed_slice(&img_embeds_bf16[start..end])
            } else {
                0x9e37_79b9_7f4a_7c15
            };
            h = fnv_mix_u64(h, tag);
            if vd == 0 {
                vd = 0xcbf2_9ce4_8422_2325;
            }
            vd = fnv_mix_u64(vd, idx as u64);
            vd = fnv_mix_u64(vd, tag);
            img_cursor += 1;
        }
        let len = idx + 1;
        if len.is_multiple_of(64) {
            out.push((len, h, vd));
        }
    }
    (out, h, vd)
}
