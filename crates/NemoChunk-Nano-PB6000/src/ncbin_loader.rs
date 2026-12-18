use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use fancy_regex::Regex;
use crate::model_config::{
    AVAILABLE_TOOLS_END_ID, AVAILABLE_TOOLS_START_ID, BOS_TOKEN_ID, EOS_TOKEN_ID,
    INST_END_TOKEN_ID, INST_START_TOKEN_ID, MODEL_SETTINGS_END_ID, MODEL_SETTINGS_START_ID,
    ReasoningEffort, SYSTEM_PROMPT_END_ID, SYSTEM_PROMPT_START_ID,
};
use crate::model_config::{FfnType, MixerType, NemoChonkConfig};
use crate::ncbin_format::{NcBinEntry, NcBinReader, TENSOR_ALIGN};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VramTensorSlice {
    pub offset: u64,
    pub nbytes: u64,
    pub tensor_scale_bits: u32,
}

impl VramTensorSlice {
    pub fn from_entry(entry: &NcBinEntry) -> Self {
        Self {
            offset: entry.offset,
            nbytes: entry.nbytes,
            tensor_scale_bits: entry.tensor_scale.to_bits(),
        }
    }

    #[inline]
    pub fn tensor_scale(self) -> f32 {
        f32::from_bits(self.tensor_scale_bits)
    }

    #[inline]
    pub fn device_addr(self, vram_base: u64) -> u64 {
        vram_base + self.offset
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Nvfp4WeightRef {
    pub data: VramTensorSlice,
    pub scales_linear: VramTensorSlice,
    pub scales_swizzled: Option<VramTensorSlice>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Fp8WeightRef {
    pub data: VramTensorSlice,
    pub scales: VramTensorSlice,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockVramPointers {
    pub block_index: usize,
    pub mixer: MixerType,
    pub ffn: FfnType,
    pub tensor_count: usize,
    pub first_offset: u64,
    pub total_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct FlatVramPointerTable {
    config: NemoChonkConfig,
    payload_bytes: u64,
    total_entries: usize,
    all_256b_aligned: bool,
    tok_embeddings: VramTensorSlice,
    final_norm: VramTensorSlice,
    wide_residual_readout: VramTensorSlice,
    target_lm_head_fp8: Option<Fp8WeightRef>,
    draft_lm_head_nvfp4: Option<Nvfp4WeightRef>,
    blocks: Vec<BlockVramPointers>,
    mtp_tensor_count: usize,
    flat_slices: Vec<(String, VramTensorSlice)>,
}

impl FlatVramPointerTable {
    pub fn from_ncbin_file(path: impl AsRef<Path>) -> Result<Self> {
        let reader = NcBinReader::open_manifest(path.as_ref())
            .with_context(|| format!("open .ncbin manifest at {}", path.as_ref().display()))?;
        let manifest = reader.manifest();

        let mut all_256b_aligned = true;
        let mut flat_slices = Vec::with_capacity(manifest.entries.len());
        let mut by_block: Vec<(usize, u64, u64)> = vec![(0, u64::MAX, 0); manifest.config.blocks.len()];
        let mut mtp_tensor_count = 0usize;

        for entry in &manifest.entries {
            if !entry.offset.is_multiple_of(TENSOR_ALIGN as u64) {
                all_256b_aligned = false;
            }
            if entry.offset + entry.nbytes > manifest.data_len {
                bail!(
                    "tensor '{}' range [{}..{}) exceeds payload length {}",
                    entry.name,
                    entry.offset,
                    entry.offset + entry.nbytes,
                    manifest.data_len
                );
            }
            let slice = VramTensorSlice::from_entry(entry);
            flat_slices.push((entry.name.clone(), slice));

            if let Some(rest) = entry.name.strip_prefix('b')
                && let Some((idx_str, _)) = rest.split_once('.')
                && let Ok(b_idx) = idx_str.parse::<usize>()
                && b_idx < by_block.len()
            {
                let slot = &mut by_block[b_idx];
                slot.0 += 1;
                slot.1 = slot.1.min(entry.offset);
                slot.2 += entry.nbytes;
            } else if entry.name.starts_with("mtp.") {
                mtp_tensor_count += 1;
            }
        }

        let tok_embeddings = VramTensorSlice::from_entry(reader.entry("tok_embeddings")?);
        let final_norm = VramTensorSlice::from_entry(reader.entry("final_norm")?);
        let wide_residual_readout =
            VramTensorSlice::from_entry(reader.entry("wide_residual_readout")?);

        let target_lm_head_fp8 = match (
            reader.entry("lm_head.fp8_u8"),
            reader.entry("lm_head.fp8_sc"),
        ) {
            (Ok(u8_e), Ok(sc_e)) => Some(Fp8WeightRef {
                data: VramTensorSlice::from_entry(u8_e),
                scales: VramTensorSlice::from_entry(sc_e),
            }),
            _ => None,
        };

        let draft_lm_head_nvfp4 = match (
            reader.entry("lm_head_draft.nvfp4.u8"),
            reader.entry("lm_head_draft.nvfp4.sc"),
        ) {
            (Ok(u8_e), Ok(sc_e)) => Some(Nvfp4WeightRef {
                data: VramTensorSlice::from_entry(u8_e),
                scales_linear: VramTensorSlice::from_entry(sc_e),
                scales_swizzled: reader
                    .entry("lm_head_draft.nvfp4.sc_swz")
                    .ok()
                    .map(VramTensorSlice::from_entry),
            }),
            _ => None,
        };

        let blocks: Vec<BlockVramPointers> = manifest
            .config
            .blocks
            .iter()
            .enumerate()
            .map(|(i, spec)| {
                let (count, first_off, total_bytes) = by_block[i];
                BlockVramPointers {
                    block_index: i,
                    mixer: spec.mixer,
                    ffn: spec.ffn,
                    tensor_count: count,
                    first_offset: if first_off == u64::MAX { 0 } else { first_off },
                    total_bytes,
                }
            })
            .collect();

        Ok(Self {
            config: manifest.config.clone(),
            payload_bytes: manifest.data_len,
            total_entries: manifest.entries.len(),
            all_256b_aligned,
            tok_embeddings,
            final_norm,
            wide_residual_readout,
            target_lm_head_fp8,
            draft_lm_head_nvfp4,
            blocks,
            mtp_tensor_count,
            flat_slices,
        })
    }

    pub fn config(&self) -> &NemoChonkConfig {
        &self.config
    }

    pub fn payload_bytes(&self) -> u64 {
        self.payload_bytes
    }

    pub fn total_entries(&self) -> usize {
        self.total_entries
    }

    pub fn all_tensors_256b_aligned(&self) -> bool {
        self.all_256b_aligned
    }

    pub fn tok_embeddings(&self) -> VramTensorSlice {
        self.tok_embeddings
    }

    pub fn final_norm(&self) -> VramTensorSlice {
        self.final_norm
    }

    pub fn wide_residual_readout(&self) -> VramTensorSlice {
        self.wide_residual_readout
    }

    pub fn target_lm_head_fp8(&self) -> Option<Fp8WeightRef> {
        self.target_lm_head_fp8
    }

    pub fn draft_lm_head_nvfp4(&self) -> Option<Nvfp4WeightRef> {
        self.draft_lm_head_nvfp4
    }

    pub fn blocks(&self) -> &[BlockVramPointers] {
        &self.blocks
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp_tensor_count > 0
    }

    pub fn slices(&self) -> &[(String, VramTensorSlice)] {
        &self.flat_slices
    }
}

#[derive(Debug, Deserialize)]
struct TekkenJson {
    config: TekkenConfig,
    vocab: Vec<TekkenVocabEntry>,
    special_tokens: Vec<TekkenSpecialToken>,
}

#[derive(Debug, Deserialize)]
struct TekkenConfig {
    pattern: String,
    default_vocab_size: usize,
    default_num_special_tokens: usize,
}

#[derive(Debug, Deserialize)]
struct TekkenVocabEntry {
    rank: u32,
    token_bytes: String,
}

#[derive(Debug, Deserialize)]
struct TekkenSpecialToken {
    rank: u32,
    token_str: String,
}

pub struct TekkenTokenizer {
    pattern: Regex,
    num_special: u32,
    vocab_size: usize,
    encoder: HashMap<Vec<u8>, u32>,
    decoder: Vec<Vec<u8>>,
    special_by_id: Vec<Option<String>>,
}

impl TekkenTokenizer {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let raw = std::fs::read_to_string(path.as_ref())
            .with_context(|| format!("read tekken.json at {}", path.as_ref().display()))?;
        Self::from_json_str(&raw)
    }

    pub fn from_json_str(raw: &str) -> Result<Self> {
        let parsed: TekkenJson = serde_json::from_str(raw).context("parse tekken.json")?;
        let num_special = parsed.config.default_num_special_tokens;
        let max_bpe = parsed.config.default_vocab_size.saturating_sub(num_special);
        let pattern = Regex::new(&parsed.config.pattern).context("compile tekken regex")?;

        let mut encoder = HashMap::with_capacity(max_bpe);
        let mut decoder = vec![Vec::new(); max_bpe];
        for entry in parsed.vocab {
            let r = entry.rank as usize;
            if r >= max_bpe {
                continue;
            }
            let bytes = STANDARD
                .decode(&entry.token_bytes)
                .with_context(|| format!("decode base64 rank {r}"))?;
            encoder.entry(bytes.clone()).or_insert(entry.rank);
            decoder[r] = bytes;
        }

        let mut special_by_id = vec![None; num_special];
        for st in parsed.special_tokens {
            let idx = st.rank as usize;
            if idx < num_special {
                special_by_id[idx] = Some(st.token_str);
            }
        }

        Ok(Self {
            pattern,
            num_special: num_special as u32,
            vocab_size: parsed.config.default_vocab_size,
            encoder,
            decoder,
            special_by_id,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut covered = 0usize;
        for res in self.pattern.find_iter(text) {
            match res {
                Ok(mat) => {
                    if mat.start() > covered {
                        self.encode_raw_fallback(&text.as_bytes()[covered..mat.start()], &mut out);
                    }
                    let piece = mat.as_str().as_bytes();
                    if let Some(&rank) = self.encoder.get(piece) {
                        out.push(self.num_special + rank);
                    } else {
                        self.bpe_encode_piece(piece, &mut out);
                    }
                    covered = mat.end();
                }
                Err(_) => {
                    self.encode_raw_fallback(&text.as_bytes()[covered..], &mut out);
                    return out;
                }
            }
        }
        if covered < text.len() {
            self.encode_raw_fallback(&text.as_bytes()[covered..], &mut out);
        }
        out
    }

    fn encode_raw_fallback(&self, bytes: &[u8], out: &mut Vec<u32>) {
        for chunk in bytes.chunks(256) {
            self.bpe_encode_piece(chunk, out);
        }
    }

    fn bpe_encode_piece(&self, piece: &[u8], out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        if piece.len() > 512 {
            for sub in piece.chunks(256) {
                self.bpe_encode_piece(sub, out);
            }
            return;
        }
        let mut parts: Vec<Vec<u8>> = piece.iter().map(|&b| vec![b]).collect();
        while parts.len() > 1 {
            let mut best_rank = u32::MAX;
            let mut best_idx = None;
            let mut merged = Vec::new();
            for i in 0..parts.len() - 1 {
                merged.clear();
                merged.extend_from_slice(&parts[i]);
                merged.extend_from_slice(&parts[i + 1]);
                if let Some(&rank) = self.encoder.get(&merged)
                    && rank < best_rank
                {
                    best_rank = rank;
                    best_idx = Some(i);
                }
            }
            let Some(idx) = best_idx else {
                break;
            };
            let right = parts.remove(idx + 1);
            parts[idx].extend_from_slice(&right);
        }
        for p in parts {
            if let Some(&rank) = self.encoder.get(&p) {
                out.push(self.num_special + rank);
            } else {
                for &b in &p {
                    if let Some(&rank) = self.encoder.get(&[b][..]) {
                        out.push(self.num_special + rank);
                    }
                }
            }
        }
    }

    pub fn decode_token_bytes(&self, id: u32) -> &[u8] {
        if id < self.num_special {
            if let Some(Some(s)) = self.special_by_id.get(id as usize) {
                return s.as_bytes();
            }
            return &[];
        }
        let rank = (id - self.num_special) as usize;
        self.decoder.get(rank).map_or(&[], Vec::as_slice)
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend_from_slice(self.decode_token_bytes(id));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MistralChatMessage {
    pub role: String,
    pub content: String,
}

impl MistralChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".to_string(),
            content: content.into(),
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".to_string(),
            content: content.into(),
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: "assistant".to_string(),
            content: content.into(),
        }
    }
}

pub fn render_mistral_v15_chat(
    tok: &TekkenTokenizer,
    messages: &[MistralChatMessage],
    tools: Option<&[Value]>,
    reasoning_effort: ReasoningEffort,
) -> Vec<u32> {
    let mut ids = Vec::with_capacity(256);
    ids.push(BOS_TOKEN_ID);

    let mut sys_parts = Vec::new();
    let mut idx = 0usize;
    while idx < messages.len() && matches!(messages[idx].role.as_str(), "system" | "developer") {
        if !messages[idx].content.is_empty() {
            sys_parts.push(messages[idx].content.as_str());
        }
        idx += 1;
    }

    if !sys_parts.is_empty() {
        ids.push(SYSTEM_PROMPT_START_ID);
        ids.extend_from_slice(&tok.encode(&sys_parts.join("\n\n")));
        ids.push(SYSTEM_PROMPT_END_ID);
    }

    if let Some(tool_list) = tools
        && !tool_list.is_empty()
        && let Ok(serialized) = serde_json::to_string(tool_list)
    {
        ids.push(AVAILABLE_TOOLS_START_ID);
        ids.extend_from_slice(&tok.encode(&serialized));
        ids.push(AVAILABLE_TOOLS_END_ID);
    }

    if let Some(effort_str) = reasoning_effort.as_model_setting() {
        ids.push(MODEL_SETTINGS_START_ID);
        let setting = format!(r#"{{"reasoning_effort": "{effort_str}"}}"#);
        ids.extend_from_slice(&tok.encode(&setting));
        ids.push(MODEL_SETTINGS_END_ID);
    }

    for msg in &messages[idx..] {
        match msg.role.as_str() {
            "user" => {
                ids.push(INST_START_TOKEN_ID);
                ids.extend_from_slice(&tok.encode(&msg.content));
                ids.push(INST_END_TOKEN_ID);
            }
            "assistant" => {
                ids.extend_from_slice(&tok.encode(&msg.content));
                ids.push(EOS_TOKEN_ID);
            }
            _ => {
                ids.extend_from_slice(&tok.encode(&msg.content));
            }
        }
    }

    ids
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsyncPinnedRingConfig {
    pub chunk_bytes: usize,
    pub ring_slots: usize,
    pub reader_threads: usize,
    pub use_o_direct: bool,
}

impl Default for AsyncPinnedRingConfig {
    fn default() -> Self {
        Self {
            chunk_bytes: 128 * 1024 * 1024,
            ring_slots: 2,
            reader_threads: 8,
            use_o_direct: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsyncRingStreamReport {
    pub bytes_transferred: usize,
    pub chunks_processed: usize,
    pub overlapped_chunks: usize,
    pub file_opens: usize,
    pub ring_slots_used: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct AsyncPinnedRingLoader {
    cfg: AsyncPinnedRingConfig,
}

impl AsyncPinnedRingLoader {
    pub fn new(cfg: AsyncPinnedRingConfig) -> Self {
        Self {
            cfg: AsyncPinnedRingConfig {
                chunk_bytes: cfg.chunk_bytes.max(4096),
                ring_slots: cfg.ring_slots.max(2),
                reader_threads: cfg.reader_threads.max(1),
                use_o_direct: cfg.use_o_direct,
            },
        }
    }

    pub fn stream_into_device_sink<F>(
        &self,
        path: impl AsRef<Path>,
        data_offset: u64,
        payload_len: usize,
        mut device_copy_fn: F,
    ) -> Result<AsyncRingStreamReport>
    where
        F: FnMut(usize, &[u8]) -> Result<()>,
    {
        use std::fs::File;
        use std::os::unix::fs::FileExt;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::mpsc;

        if payload_len == 0 {
            return Ok(AsyncRingStreamReport {
                bytes_transferred: 0,
                chunks_processed: 0,
                overlapped_chunks: 0,
                file_opens: 0,
                ring_slots_used: 0,
            });
        }

        let path = path.as_ref().to_path_buf();
        let chunk_bytes = self.cfg.chunk_bytes;
        let ring_slots = self.cfg.ring_slots;
        let num_readers = self.cfg.reader_threads;
        let use_o_direct = self.cfg.use_o_direct;

        let file_opens = Arc::new(AtomicUsize::new(0));
        let mut persistent_files: Vec<Arc<File>> = Vec::with_capacity(num_readers);
        for _ in 0..num_readers {
            #[cfg(target_os = "linux")]
            let file = if use_o_direct {
                use std::os::unix::fs::OpenOptionsExt;
                std::fs::OpenOptions::new()
                    .read(true)
                    .custom_flags(libc::O_DIRECT)
                    .open(&path)
                    .or_else(|_| File::open(&path))
                    .with_context(|| format!("open {}", path.display()))?
            } else {
                File::open(&path).with_context(|| format!("open {}", path.display()))?
            };
            #[cfg(not(target_os = "linux"))]
            let file = {
                let _ = use_o_direct;
                File::open(&path).with_context(|| format!("open {}", path.display()))?
            };
            file_opens.fetch_add(1, Ordering::Relaxed);
            persistent_files.push(Arc::new(file));
        }

        let (free_tx, free_rx) = mpsc::channel::<Vec<u8>>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(usize, usize, Vec<u8>)>>();

        for _ in 0..ring_slots {
            free_tx
                .send(vec![0u8; chunk_bytes])
                .map_err(|_| anyhow::anyhow!("ring init failed"))?;
        }

        let producer = std::thread::spawn(move || {
            let mut offset = 0usize;
            while offset < payload_len {
                let Ok(mut buf) = free_rx.recv() else {
                    break;
                };
                let take = (payload_len - offset).min(chunk_bytes);
                let per_worker = take.div_ceil(persistent_files.len());
                let read_res: Result<()> = std::thread::scope(|scope| {
                    let mut handles = Vec::new();
                    let mut rem_slice = &mut buf[..take];
                    let mut sub_off = 0usize;
                    for f in &persistent_files {
                        if rem_slice.is_empty() {
                            break;
                        }
                        let len = rem_slice.len().min(per_worker);
                        let (part, rest) = rem_slice.split_at_mut(len);
                        rem_slice = rest;
                        let f_ref = Arc::clone(f);
                        let file_off = data_offset + (offset + sub_off) as u64;
                        sub_off += len;
                        handles.push(scope.spawn(move || -> Result<()> {
                            f_ref.read_exact_at(part, file_off)?;
                            Ok(())
                        }));
                    }
                    for h in handles {
                        h.join()
                            .map_err(|_| anyhow::anyhow!("persistent reader panicked"))??;
                    }
                    Ok(())
                });
                match read_res {
                    Ok(()) => {
                        if ready_tx.send(Ok((offset, take, buf))).is_err() {
                            break;
                        }
                    }
                    Err(err) => {
                        let _ = ready_tx.send(Err(err));
                        break;
                    }
                }
                offset += take;
            }
        });

        let mut chunks_processed = 0usize;
        let mut bytes_transferred = 0usize;
        let mut copy_err: Option<anyhow::Error> = None;

        while let Ok(item) = ready_rx.recv() {
            match item {
                Ok((offset, take, buf)) => {
                    if let Err(err) = device_copy_fn(offset, &buf[..take]) {
                        copy_err = Some(err);
                        break;
                    }
                    chunks_processed += 1;
                    bytes_transferred += take;
                    let _ = free_tx.send(buf);
                }
                Err(err) => {
                    copy_err = Some(err);
                    break;
                }
            }
        }
        drop(free_tx);
        let _ = producer.join();

        if let Some(err) = copy_err {
            return Err(err);
        }

        let overlapped_chunks = chunks_processed.saturating_sub(1);
        Ok(AsyncRingStreamReport {
            bytes_transferred,
            chunks_processed,
            overlapped_chunks,
            file_opens: file_opens.load(Ordering::Relaxed),
            ring_slots_used: ring_slots.min(chunks_processed.max(1)),
        })
    }
}
