//! Tensor-parallel runtime support: zero-alloc compact binary rank-0 -> rank-1
//! follower control channel and `EngineRunner` wrapping `NemoChonkGpuEngine`.

use std::io::{ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::ops::Deref;
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use nemochonk_core::{ChunkImageEmbeds, Gb10GreenCtxLadder, HIDDEN_SIZE};
use nemochonk_model::gpu_engine::{
    EngineOptions, GpuSampleReq, NemoChonkGpuEngine, SpecDecodeOutcome,
};
use nemochonk_model::prefix_cache::MAX_CACHED_PREFIX_TOKENS;

const CMD_MAGIC: [u8; 2] = *b"P1";
const REPLY_MAGIC: [u8; 2] = *b"PR";
const CMD_HEADER_LEN: usize = 16;
const REPLY_HEADER_LEN: usize = 24;
const SAMPLE_WIRE_LEN: usize = 20;
const PAIR_WIRE_LEN: usize = 6;
const MAX_MIRROR_FRAME_BYTES: usize = 64 * 1024 * 1024;

const FLAG_ACK_REQUIRED: u8 = 1;

const REPLY_OK: u8 = 0;
const REPLY_SLOT_BUSY: u8 = 1;
const REPLY_ERR: u8 = 2;

const OP_ALLOC_SLOT: u8 = 1;
const OP_FREE_SLOT: u8 = 2;
const OP_RESTORE_CACHED_PREFIX: u8 = 3;
const OP_CHECKPOINT_SLOT_PREFIX: u8 = 4;
const OP_SELECT_STREAMS: u8 = 5;
const OP_LAUNCH_PREFILL_CHUNK_ASYNC: u8 = 6;
const OP_POLL_PREFILL_DONE: u8 = 7;
const OP_TAKE_PREFILL_RESULT: u8 = 8;
const OP_STEP_DECODE_WHILE_PREFILL_GPU: u8 = 9;
const OP_STEP_MIXED_PREFILL_AND_DECODE_GPU: u8 = 10;
const OP_PREFILL_RAGGED_BATCH_GPU_EX: u8 = 11;
const OP_DECODE_BATCH_GPU: u8 = 12;
const OP_DECODE_SPECULATIVE_MTP_C1_GPU: u8 = 13;
const OP_DECODE_BATCH_GREEDY: u8 = 14;
const OP_PREFILL_FULL: u8 = 15;
const OP_CHECK_BNB_LM_HEAD_PARITY: u8 = 16;
const OP_SET_OPTS: u8 = 17;
const OP_SHUTDOWN: u8 = 18;
const OP_ALLOC_AND_RESTORE: u8 = 19;
const OP_PREFILL_RAGGED_WITH_IMAGES: u8 = 20;

const PENDING_FLUSH_THRESHOLD_BYTES: usize = 2048;
const FOLLOWER_READ_BUF_BYTES: usize = 65_536;

const SET_OPT_MTP_ENABLED: u8 = 1 << 0;
const SET_OPT_MTP_ADAPTIVE: u8 = 1 << 1;
const SET_OPT_MTP_FP8_LM_HEAD: u8 = 1 << 2;
const SET_OPT_HAS_MAX_PREFILL_CHUNK: u8 = 1 << 3;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct GpuSampleWire {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u64,
}

impl From<&GpuSampleReq> for GpuSampleWire {
    fn from(r: &GpuSampleReq) -> Self {
        Self {
            temperature: r.temperature,
            top_p: r.top_p,
            min_p: r.min_p,
            seed: r.seed,
        }
    }
}

impl From<&GpuSampleWire> for GpuSampleReq {
    fn from(w: &GpuSampleWire) -> Self {
        Self {
            temperature: w.temperature,
            top_p: w.top_p,
            min_p: w.min_p,
            seed: w.seed,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SetOptsWire {
    mtp_enabled: bool,
    mtp_adaptive: bool,
    mtp_depth: usize,
    draft_shortlist_vocab: i32,
    mtp_use_fp8_lm_head: bool,
    max_prefill_chunk: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CmdHeader {
    opcode: u8,
    flags: u8,
    seq: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ReplyOutcome {
    Value(u64),
    SlotBusy,
    Err(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DecodedReply {
    seq: u64,
    outcome: ReplyOutcome,
}

type ChunkMeta = (usize, usize, usize, Option<GpuSampleReq>);

fn ladder_to_u8(l: Gb10GreenCtxLadder) -> u8 {
    match l {
        Gb10GreenCtxLadder::FullGpu => 0,
        Gb10GreenCtxLadder::RaggedInline => 1,
        Gb10GreenCtxLadder::LightMixed => 2,
        Gb10GreenCtxLadder::HeavyMixed => 3,
        Gb10GreenCtxLadder::LongCtxFallback => 4,
    }
}

fn ladder_from_u8(v: u8) -> Result<Gb10GreenCtxLadder> {
    match v {
        0 => Ok(Gb10GreenCtxLadder::FullGpu),
        1 => Ok(Gb10GreenCtxLadder::RaggedInline),
        2 => Ok(Gb10GreenCtxLadder::LightMixed),
        3 => Ok(Gb10GreenCtxLadder::HeavyMixed),
        4 => Ok(Gb10GreenCtxLadder::LongCtxFallback),
        other => bail!("unknown Gb10 ladder id {other}"),
    }
}

#[cfg(test)]
fn ladder_to_label(l: Gb10GreenCtxLadder) -> String {
    l.label().to_string()
}

#[cfg(test)]
fn ladder_from_label(label: &str) -> Result<Gb10GreenCtxLadder> {
    match label {
        "full_gpu_48_0" => Ok(Gb10GreenCtxLadder::FullGpu),
        "ragged_inline_48_0" => Ok(Gb10GreenCtxLadder::RaggedInline),
        "light_mixed_32_16" => Ok(Gb10GreenCtxLadder::LightMixed),
        "heavy_mixed_40_8" => Ok(Gb10GreenCtxLadder::HeavyMixed),
        "long_ctx_24_24" => Ok(Gb10GreenCtxLadder::LongCtxFallback),
        other => bail!("unknown Gb10 ladder label '{other}'"),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum MirrorCmd {
    AllocSlot,
    FreeSlot {
        slot: usize,
    },
    RestoreCachedPrefix {
        slot: usize,
        prompt_tokens: Vec<u32>,
    },
    CheckpointSlotPrefix {
        slot: usize,
        prompt_tokens: Vec<u32>,
    },
    SelectStreams {
        ladder: String,
    },
    LaunchPrefillChunkAsync {
        ladder: String,
        slot: usize,
        tokens: Vec<u32>,
        sample: Option<GpuSampleWire>,
    },
    PollPrefillDone,
    TakePrefillResult,
    StepDecodeWhilePrefillGpu {
        ladder: String,
        pairs: Vec<(usize, u32)>,
        samples: Vec<GpuSampleWire>,
    },
    StepMixedPrefillAndDecodeGpu {
        ladder: String,
        prefill_slot: usize,
        prefill_tokens: Vec<u32>,
        prefill_final_sample: Option<GpuSampleWire>,
        pairs: Vec<(usize, u32)>,
        samples: Vec<GpuSampleWire>,
    },
    PrefillRaggedBatchGpuEx {
        chunks: Vec<(usize, Vec<u32>, Option<GpuSampleWire>)>,
        skip_mtp_prefill: bool,
    },
    DecodeBatchGpu {
        pairs: Vec<(usize, u32)>,
        samples: Option<Vec<GpuSampleWire>>,
        use_decode_stream: bool,
    },
    DecodeSpeculativeMtpC1Gpu {
        slot: usize,
        cur_token: u32,
        sample: Option<GpuSampleWire>,
        #[serde(default)]
        leader_depth: Option<usize>,
    },
    DecodeBatchGreedy {
        pairs: Vec<(usize, u32)>,
        use_decode_stream: bool,
    },
    PrefillFull {
        slot: usize,
        tokens: Vec<u32>,
    },
    CheckBnbLmHeadParity,
    SetOpts {
        mtp_enabled: bool,
        mtp_adaptive: bool,
        mtp_depth: usize,
        draft_shortlist_vocab: i32,
        mtp_use_fp8_lm_head: bool,
        #[serde(default)]
        max_prefill_chunk: Option<usize>,
    },
    Shutdown,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MirrorReply {
    pub ok: bool,
    pub error: Option<String>,
}

fn begin_cmd(buf: &mut Vec<u8>, opcode: u8, flags: u8, seq: u64) {
    buf.clear();
    buf.extend_from_slice(&CMD_MAGIC);
    buf.push(opcode);
    buf.push(flags);
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&seq.to_le_bytes());
}

fn finish_cmd(buf: &mut [u8]) -> Result<()> {
    let payload_len = u32::try_from(buf.len() - CMD_HEADER_LEN).context("mirror frame too large")?;
    buf[4..8].copy_from_slice(&payload_len.to_le_bytes());
    Ok(())
}

fn push_slot(buf: &mut Vec<u8>, slot: usize) -> Result<()> {
    let s = u16::try_from(slot).with_context(|| format!("slot {slot} exceeds u16 wire limit"))?;
    buf.extend_from_slice(&s.to_le_bytes());
    Ok(())
}

fn push_u16_len(buf: &mut Vec<u8>, len: usize, label: &str) -> Result<()> {
    let n = u16::try_from(len).with_context(|| format!("{label} count {len} exceeds u16"))?;
    buf.extend_from_slice(&n.to_le_bytes());
    Ok(())
}

fn push_tokens(buf: &mut Vec<u8>, tokens: &[u32]) -> Result<()> {
    let n = u32::try_from(tokens.len()).context("token slice exceeds u32")?;
    buf.extend_from_slice(&n.to_le_bytes());
    buf.reserve(tokens.len() * 4);
    for &t in tokens {
        buf.extend_from_slice(&t.to_le_bytes());
    }
    Ok(())
}

fn push_sample(buf: &mut Vec<u8>, s: &GpuSampleReq) {
    buf.extend_from_slice(&s.temperature.to_le_bytes());
    buf.extend_from_slice(&s.top_p.to_le_bytes());
    buf.extend_from_slice(&s.min_p.to_le_bytes());
    buf.extend_from_slice(&s.seed.to_le_bytes());
}

fn push_pairs(buf: &mut Vec<u8>, pairs: &[(usize, u32)]) -> Result<()> {
    buf.reserve(pairs.len() * PAIR_WIRE_LEN);
    for &(slot, tok) in pairs {
        push_slot(buf, slot)?;
        buf.extend_from_slice(&tok.to_le_bytes());
    }
    Ok(())
}

fn push_samples(buf: &mut Vec<u8>, samples: &[GpuSampleReq]) {
    buf.reserve(samples.len() * SAMPLE_WIRE_LEN);
    for s in samples {
        push_sample(buf, s);
    }
}

fn encode_empty(buf: &mut Vec<u8>, opcode: u8, seq: u64, flags: u8) -> Result<()> {
    begin_cmd(buf, opcode, flags, seq);
    finish_cmd(buf)
}

fn encode_free_slot(buf: &mut Vec<u8>, seq: u64, flags: u8, slot: usize) -> Result<()> {
    begin_cmd(buf, OP_FREE_SLOT, flags, seq);
    push_slot(buf, slot)?;
    finish_cmd(buf)
}

fn truncate_prefix_match_tokens(tokens: &[u32], max_cached_prefix_tokens: usize) -> &[u32] {
    let keep = max_cached_prefix_tokens.saturating_add(1);
    &tokens[..tokens.len().min(keep)]
}

fn pack_alloc_and_restore_reply(slot: usize, restored: usize) -> Result<u64> {
    let s = u16::try_from(slot).with_context(|| format!("slot {slot} exceeds u16 wire limit"))?;
    let r = u32::try_from(restored)
        .with_context(|| format!("restored count {restored} exceeds u32 wire limit"))?;
    Ok((u64::from(s) << 32) | u64::from(r))
}

fn unpack_alloc_and_restore_reply(packed: u64) -> (usize, usize) {
    let slot = (packed >> 32) as usize;
    let restored = (packed & 0xFFFF_FFFF) as usize;
    (slot, restored)
}

fn encode_alloc_and_restore(
    buf: &mut Vec<u8>,
    seq: u64,
    flags: u8,
    tokens: &[u32],
) -> Result<()> {
    begin_cmd(buf, OP_ALLOC_AND_RESTORE, flags, seq);
    push_tokens(buf, tokens)?;
    finish_cmd(buf)
}

fn encode_slot_tokens(
    buf: &mut Vec<u8>,
    opcode: u8,
    seq: u64,
    flags: u8,
    slot: usize,
    tokens: &[u32],
) -> Result<()> {
    begin_cmd(buf, opcode, flags, seq);
    push_slot(buf, slot)?;
    push_tokens(buf, tokens)?;
    finish_cmd(buf)
}

fn encode_select_streams(
    buf: &mut Vec<u8>,
    seq: u64,
    flags: u8,
    ladder: Gb10GreenCtxLadder,
) -> Result<()> {
    begin_cmd(buf, OP_SELECT_STREAMS, flags, seq);
    buf.push(ladder_to_u8(ladder));
    finish_cmd(buf)
}

fn encode_launch_prefill_async(
    buf: &mut Vec<u8>,
    seq: u64,
    flags: u8,
    ladder: Gb10GreenCtxLadder,
    slot: usize,
    tokens: &[u32],
    sample: Option<GpuSampleReq>,
) -> Result<()> {
    begin_cmd(buf, OP_LAUNCH_PREFILL_CHUNK_ASYNC, flags, seq);
    buf.push(ladder_to_u8(ladder));
    buf.push(u8::from(sample.is_some()));
    push_slot(buf, slot)?;
    if let Some(ref s) = sample {
        push_sample(buf, s);
    }
    push_tokens(buf, tokens)?;
    finish_cmd(buf)
}

fn encode_step_decode_while_prefill(
    buf: &mut Vec<u8>,
    seq: u64,
    flags: u8,
    ladder: Gb10GreenCtxLadder,
    pairs: &[(usize, u32)],
    samples: &[GpuSampleReq],
) -> Result<()> {
    begin_cmd(buf, OP_STEP_DECODE_WHILE_PREFILL_GPU, flags, seq);
    buf.push(ladder_to_u8(ladder));
    push_u16_len(buf, pairs.len(), "pairs")?;
    push_u16_len(buf, samples.len(), "samples")?;
    push_pairs(buf, pairs)?;
    push_samples(buf, samples);
    finish_cmd(buf)
}

struct MixedStepWire<'a> {
    ladder: Gb10GreenCtxLadder,
    prefill_slot: usize,
    prefill_tokens: &'a [u32],
    prefill_final_sample: Option<GpuSampleReq>,
    pairs: &'a [(usize, u32)],
    samples: &'a [GpuSampleReq],
}

fn encode_step_mixed_prefill_and_decode(
    buf: &mut Vec<u8>,
    seq: u64,
    flags: u8,
    step: MixedStepWire<'_>,
) -> Result<()> {
    begin_cmd(buf, OP_STEP_MIXED_PREFILL_AND_DECODE_GPU, flags, seq);
    buf.push(ladder_to_u8(step.ladder));
    buf.push(u8::from(step.prefill_final_sample.is_some()));
    push_slot(buf, step.prefill_slot)?;
    push_u16_len(buf, step.pairs.len(), "pairs")?;
    push_u16_len(buf, step.samples.len(), "samples")?;
    if let Some(ref s) = step.prefill_final_sample {
        push_sample(buf, s);
    }
    push_tokens(buf, step.prefill_tokens)?;
    push_pairs(buf, step.pairs)?;
    push_samples(buf, step.samples);
    finish_cmd(buf)
}

fn encode_prefill_ragged(
    buf: &mut Vec<u8>,
    seq: u64,
    flags: u8,
    chunks: &[(usize, &[u32], Option<GpuSampleReq>)],
    skip_mtp_prefill: bool,
) -> Result<()> {
    begin_cmd(buf, OP_PREFILL_RAGGED_BATCH_GPU_EX, flags, seq);
    buf.push(u8::from(skip_mtp_prefill));
    push_u16_len(buf, chunks.len(), "chunks")?;
    for &(slot, toks, sample) in chunks {
        push_slot(buf, slot)?;
        buf.push(u8::from(sample.is_some()));
        if let Some(ref s) = sample {
            push_sample(buf, s);
        }
        push_tokens(buf, toks)?;
    }
    finish_cmd(buf)
}

fn encode_prefill_ragged_with_images(
    buf: &mut Vec<u8>,
    seq: u64,
    flags: u8,
    chunks: &[(usize, &[u32], Option<GpuSampleReq>, Option<&ChunkImageEmbeds>)],
    skip_mtp_prefill: bool,
) -> Result<()> {
    begin_cmd(buf, OP_PREFILL_RAGGED_WITH_IMAGES, flags, seq);
    buf.push(u8::from(skip_mtp_prefill));
    push_u16_len(buf, chunks.len(), "chunks")?;
    for &(slot, toks, sample, img_opt) in chunks {
        push_slot(buf, slot)?;
        buf.push(u8::from(sample.is_some()));
        if let Some(ref s) = sample {
            push_sample(buf, s);
        }
        push_tokens(buf, toks)?;
        if let Some(im) = img_opt
            && !im.is_empty()
        {
            let expected = im
                .positions
                .len()
                .checked_mul(HIDDEN_SIZE)
                .context("image rows overflow")?;
            if im.rows_bf16.len() != expected {
                bail!(
                    "image rows len {} != positions {} * HIDDEN_SIZE {}",
                    im.rows_bf16.len(),
                    im.positions.len(),
                    HIDDEN_SIZE
                );
            }
            let n = u32::try_from(im.positions.len()).context("image row count exceeds u32")?;
            buf.extend_from_slice(&n.to_le_bytes());
            buf.reserve(im.positions.len() * 4 + im.rows_bf16.len() * 2);
            for &p in &im.positions {
                buf.extend_from_slice(&p.to_le_bytes());
            }
            for &v in &im.rows_bf16 {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        } else {
            buf.extend_from_slice(&0u32.to_le_bytes());
        }
    }
    finish_cmd(buf)
}

fn encode_decode_batch_gpu(
    buf: &mut Vec<u8>,
    seq: u64,
    flags: u8,
    pairs: &[(usize, u32)],
    samples: Option<&[GpuSampleReq]>,
    use_decode_stream: bool,
) -> Result<()> {
    begin_cmd(buf, OP_DECODE_BATCH_GPU, flags, seq);
    buf.push(u8::from(use_decode_stream));
    buf.push(u8::from(samples.is_some()));
    push_u16_len(buf, pairs.len(), "pairs")?;
    push_pairs(buf, pairs)?;
    if let Some(s) = samples {
        push_u16_len(buf, s.len(), "samples")?;
        push_samples(buf, s);
    }
    finish_cmd(buf)
}

fn encode_mtp_c1(
    buf: &mut Vec<u8>,
    seq: u64,
    flags: u8,
    slot: usize,
    cur_token: u32,
    sample: Option<GpuSampleReq>,
    leader_depth: Option<usize>,
) -> Result<()> {
    begin_cmd(buf, OP_DECODE_SPECULATIVE_MTP_C1_GPU, flags, seq);
    push_slot(buf, slot)?;
    let ld = match leader_depth {
        Some(d) => d.clamp(1, 5) as u8,
        None => 0,
    };
    buf.push(ld);
    buf.push(u8::from(sample.is_some()));
    buf.extend_from_slice(&cur_token.to_le_bytes());
    if let Some(ref s) = sample {
        push_sample(buf, s);
    }
    finish_cmd(buf)
}

fn encode_decode_batch_greedy(
    buf: &mut Vec<u8>,
    seq: u64,
    flags: u8,
    pairs: &[(usize, u32)],
    use_decode_stream: bool,
) -> Result<()> {
    begin_cmd(buf, OP_DECODE_BATCH_GREEDY, flags, seq);
    buf.push(u8::from(use_decode_stream));
    push_u16_len(buf, pairs.len(), "pairs")?;
    push_pairs(buf, pairs)?;
    finish_cmd(buf)
}

fn encode_set_opts(
    buf: &mut Vec<u8>,
    seq: u64,
    flags: u8,
    opts: SetOptsWire,
) -> Result<()> {
    begin_cmd(buf, OP_SET_OPTS, flags, seq);
    let mut bits = 0u8;
    if opts.mtp_enabled {
        bits |= SET_OPT_MTP_ENABLED;
    }
    if opts.mtp_adaptive {
        bits |= SET_OPT_MTP_ADAPTIVE;
    }
    if opts.mtp_use_fp8_lm_head {
        bits |= SET_OPT_MTP_FP8_LM_HEAD;
    }
    if opts.max_prefill_chunk.is_some() {
        bits |= SET_OPT_HAS_MAX_PREFILL_CHUNK;
    }
    buf.push(bits);
    buf.push(u8::try_from(opts.mtp_depth).context("mtp_depth exceeds u8")?);
    buf.extend_from_slice(&opts.draft_shortlist_vocab.to_le_bytes());
    let mpc = u32::try_from(opts.max_prefill_chunk.unwrap_or(0))
        .context("max_prefill_chunk exceeds u32")?;
    buf.extend_from_slice(&mpc.to_le_bytes());
    finish_cmd(buf)
}

struct CursorReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> CursorReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).context("wire offset overflow")?;
        if end > self.data.len() {
            bail!(
                "truncated mirror payload: need {n} bytes at {}, len={}",
                self.pos,
                self.data.len()
            );
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.read_u32()?.to_le_bytes()))
    }

    fn read_u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.read_u32()?))
    }

    fn read_sample(&mut self) -> Result<GpuSampleReq> {
        Ok(GpuSampleReq {
            temperature: self.read_f32()?,
            top_p: self.read_f32()?,
            min_p: self.read_f32()?,
            seed: self.read_u64()?,
        })
    }

    fn read_tokens_into(&mut self, out: &mut Vec<u32>) -> Result<()> {
        let n = self.read_u32()? as usize;
        let bytes = self.take(n.checked_mul(4).context("token byte len overflow")?)?;
        out.clear();
        out.reserve(n);
        for chunk in bytes.chunks_exact(4) {
            out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(())
    }

    fn append_tokens_into(&mut self, out: &mut Vec<u32>) -> Result<(usize, usize)> {
        let n = self.read_u32()? as usize;
        let bytes = self.take(n.checked_mul(4).context("token byte len overflow")?)?;
        let start = out.len();
        out.reserve(n);
        for chunk in bytes.chunks_exact(4) {
            out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok((start, out.len()))
    }

    fn read_pairs_into(&mut self, n: usize, out: &mut Vec<(usize, u32)>) -> Result<()> {
        let bytes = self.take(
            n.checked_mul(PAIR_WIRE_LEN)
                .context("pair byte len overflow")?,
        )?;
        out.clear();
        out.reserve(n);
        for chunk in bytes.chunks_exact(PAIR_WIRE_LEN) {
            let slot = u16::from_le_bytes([chunk[0], chunk[1]]) as usize;
            let tok = u32::from_le_bytes([chunk[2], chunk[3], chunk[4], chunk[5]]);
            out.push((slot, tok));
        }
        Ok(())
    }

    fn read_samples_into(&mut self, n: usize, out: &mut Vec<GpuSampleReq>) -> Result<()> {
        let _ = n.checked_mul(SAMPLE_WIRE_LEN).context("sample byte len overflow")?;
        out.clear();
        out.reserve(n);
        for _ in 0..n {
            out.push(self.read_sample()?);
        }
        Ok(())
    }
}

struct FollowerDecoder {
    payload_buf: Vec<u8>,
    pairs: Vec<(usize, u32)>,
    samples: Vec<GpuSampleReq>,
    tokens: Vec<u32>,
    flat_tokens: Vec<u32>,
    chunk_meta: Vec<ChunkMeta>,
    chunk_images: Vec<Option<ChunkImageEmbeds>>,
}

impl FollowerDecoder {
    fn new() -> Self {
        Self {
            payload_buf: Vec::with_capacity(4096),
            pairs: Vec::with_capacity(64),
            samples: Vec::with_capacity(64),
            tokens: Vec::with_capacity(2048),
            flat_tokens: Vec::with_capacity(2048),
            chunk_meta: Vec::with_capacity(64),
            chunk_images: Vec::new(),
        }
    }

    fn read_cmd<R: Read>(&mut self, r: &mut R) -> Result<Option<CmdHeader>> {
        let mut hdr = [0u8; CMD_HEADER_LEN];
        match r.read_exact(&mut hdr) {
            Ok(()) => {}
            Err(e)
                if matches!(
                    e.kind(),
                    ErrorKind::UnexpectedEof | ErrorKind::ConnectionReset | ErrorKind::BrokenPipe
                ) =>
            {
                return Ok(None);
            }
            Err(e) => return Err(e.into()),
        }
        if hdr[0..2] != CMD_MAGIC {
            bail!(
                "invalid TP mirror command magic {:?} (expected {:?}); ensure rank0 and rank1 run matching binaries",
                &hdr[0..2],
                CMD_MAGIC
            );
        }
        let opcode = hdr[2];
        let flags = hdr[3];
        let payload_len = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
        if payload_len > MAX_MIRROR_FRAME_BYTES {
            bail!("TP mirror frame length {payload_len} exceeds limit");
        }
        let seq = u64::from_le_bytes([
            hdr[8], hdr[9], hdr[10], hdr[11], hdr[12], hdr[13], hdr[14], hdr[15],
        ]);
        self.payload_buf.resize(payload_len, 0);
        if payload_len > 0 {
            match r.read_exact(&mut self.payload_buf) {
                Ok(()) => {}
                Err(e) if e.kind() == ErrorKind::UnexpectedEof => return Ok(None),
                Err(e) => return Err(e.into()),
            }
        }
        Ok(Some(CmdHeader { opcode, flags, seq }))
    }

    fn decode_slot(&self) -> Result<usize> {
        let mut cur = CursorReader::new(&self.payload_buf);
        Ok(cur.read_u16()? as usize)
    }

    fn decode_tokens(&mut self) -> Result<()> {
        let mut cur = CursorReader::new(&self.payload_buf);
        cur.read_tokens_into(&mut self.tokens)
    }

    fn decode_slot_tokens(&mut self) -> Result<usize> {
        let mut cur = CursorReader::new(&self.payload_buf);
        let slot = cur.read_u16()? as usize;
        cur.read_tokens_into(&mut self.tokens)?;
        Ok(slot)
    }

    fn decode_select_streams(&self) -> Result<Gb10GreenCtxLadder> {
        let mut cur = CursorReader::new(&self.payload_buf);
        ladder_from_u8(cur.read_u8()?)
    }

    fn decode_launch_prefill_async(
        &mut self,
    ) -> Result<(Gb10GreenCtxLadder, usize, Option<GpuSampleReq>)> {
        let mut cur = CursorReader::new(&self.payload_buf);
        let ladder = ladder_from_u8(cur.read_u8()?)?;
        let has_sample = cur.read_u8()? != 0;
        let slot = cur.read_u16()? as usize;
        let sample = if has_sample {
            Some(cur.read_sample()?)
        } else {
            None
        };
        cur.read_tokens_into(&mut self.tokens)?;
        Ok((ladder, slot, sample))
    }

    fn decode_step_decode_while_prefill(&mut self) -> Result<Gb10GreenCtxLadder> {
        let mut cur = CursorReader::new(&self.payload_buf);
        let ladder = ladder_from_u8(cur.read_u8()?)?;
        let p_cnt = cur.read_u16()? as usize;
        let s_cnt = cur.read_u16()? as usize;
        cur.read_pairs_into(p_cnt, &mut self.pairs)?;
        cur.read_samples_into(s_cnt, &mut self.samples)?;
        Ok(ladder)
    }

    fn decode_step_mixed_prefill_and_decode(
        &mut self,
    ) -> Result<(Gb10GreenCtxLadder, usize, Option<GpuSampleReq>)> {
        let mut cur = CursorReader::new(&self.payload_buf);
        let ladder = ladder_from_u8(cur.read_u8()?)?;
        let has_ps = cur.read_u8()? != 0;
        let p_slot = cur.read_u16()? as usize;
        let p_cnt = cur.read_u16()? as usize;
        let s_cnt = cur.read_u16()? as usize;
        let p_sample = if has_ps {
            Some(cur.read_sample()?)
        } else {
            None
        };
        cur.read_tokens_into(&mut self.tokens)?;
        cur.read_pairs_into(p_cnt, &mut self.pairs)?;
        cur.read_samples_into(s_cnt, &mut self.samples)?;
        Ok((ladder, p_slot, p_sample))
    }

    fn decode_prefill_ragged(&mut self) -> Result<bool> {
        let mut cur = CursorReader::new(&self.payload_buf);
        let skip_mtp = cur.read_u8()? != 0;
        let chunk_cnt = cur.read_u16()? as usize;
        self.flat_tokens.clear();
        self.chunk_meta.clear();
        self.chunk_meta.reserve(chunk_cnt);
        for _ in 0..chunk_cnt {
            let slot = cur.read_u16()? as usize;
            let has_sample = cur.read_u8()? != 0;
            let sample = if has_sample {
                Some(cur.read_sample()?)
            } else {
                None
            };
            let (start, end) = cur.append_tokens_into(&mut self.flat_tokens)?;
            self.chunk_meta.push((slot, start, end, sample));
        }
        Ok(skip_mtp)
    }

    fn decode_prefill_ragged_with_images(&mut self) -> Result<bool> {
        let mut cur = CursorReader::new(&self.payload_buf);
        let skip_mtp = cur.read_u8()? != 0;
        let chunk_cnt = cur.read_u16()? as usize;
        self.flat_tokens.clear();
        self.chunk_meta.clear();
        self.chunk_images.clear();
        self.chunk_meta.reserve(chunk_cnt);
        self.chunk_images.reserve(chunk_cnt);
        for _ in 0..chunk_cnt {
            let slot = cur.read_u16()? as usize;
            let has_sample = cur.read_u8()? != 0;
            let sample = if has_sample {
                Some(cur.read_sample()?)
            } else {
                None
            };
            let (start, end) = cur.append_tokens_into(&mut self.flat_tokens)?;
            let n_img = cur.read_u32()? as usize;
            if n_img == 0 {
                self.chunk_images.push(None);
            } else {
                let pos_bytes = cur.take(
                    n_img
                        .checked_mul(4)
                        .context("image position byte len overflow")?,
                )?;
                let mut positions = Vec::with_capacity(n_img);
                for c in pos_bytes.chunks_exact(4) {
                    positions.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
                let n_u16 = n_img
                    .checked_mul(HIDDEN_SIZE)
                    .context("image row u16 len overflow")?;
                let row_bytes = cur.take(
                    n_u16
                        .checked_mul(2)
                        .context("image row byte len overflow")?,
                )?;
                let mut rows_bf16 = Vec::with_capacity(n_u16);
                for c in row_bytes.chunks_exact(2) {
                    rows_bf16.push(u16::from_le_bytes([c[0], c[1]]));
                }
                self.chunk_images.push(Some(ChunkImageEmbeds {
                    positions,
                    rows_bf16,
                }));
            }
            self.chunk_meta.push((slot, start, end, sample));
        }
        Ok(skip_mtp)
    }

    fn decode_batch_gpu(&mut self) -> Result<(bool, bool)> {
        let mut cur = CursorReader::new(&self.payload_buf);
        let use_decode_stream = cur.read_u8()? != 0;
        let has_samples = cur.read_u8()? != 0;
        let p_cnt = cur.read_u16()? as usize;
        cur.read_pairs_into(p_cnt, &mut self.pairs)?;
        if has_samples {
            let s_cnt = cur.read_u16()? as usize;
            cur.read_samples_into(s_cnt, &mut self.samples)?;
        } else {
            self.samples.clear();
        }
        Ok((use_decode_stream, has_samples))
    }

    fn decode_mtp_c1(&self) -> Result<(usize, u32, Option<GpuSampleReq>, Option<usize>)> {
        let mut cur = CursorReader::new(&self.payload_buf);
        let slot = cur.read_u16()? as usize;
        let ld = cur.read_u8()?;
        if ld > 5 {
            bail!("invalid leader_depth {ld} in TP mirror frame");
        }
        let leader_depth = (ld > 0).then_some(ld as usize);
        let has_sample = cur.read_u8()? != 0;
        let cur_token = cur.read_u32()?;
        let sample = if has_sample {
            Some(cur.read_sample()?)
        } else {
            None
        };
        Ok((slot, cur_token, sample, leader_depth))
    }

    fn decode_batch_greedy(&mut self) -> Result<bool> {
        let mut cur = CursorReader::new(&self.payload_buf);
        let use_decode_stream = cur.read_u8()? != 0;
        let p_cnt = cur.read_u16()? as usize;
        cur.read_pairs_into(p_cnt, &mut self.pairs)?;
        Ok(use_decode_stream)
    }

    fn decode_set_opts(&self) -> Result<SetOptsWire> {
        let mut cur = CursorReader::new(&self.payload_buf);
        let bits = cur.read_u8()?;
        let mtp_depth = cur.read_u8()? as usize;
        let draft_shortlist_vocab = cur.read_i32()?;
        let mpc_raw = cur.read_u32()? as usize;
        Ok(SetOptsWire {
            mtp_enabled: (bits & SET_OPT_MTP_ENABLED) != 0,
            mtp_adaptive: (bits & SET_OPT_MTP_ADAPTIVE) != 0,
            mtp_depth,
            draft_shortlist_vocab,
            mtp_use_fp8_lm_head: (bits & SET_OPT_MTP_FP8_LM_HEAD) != 0,
            max_prefill_chunk: ((bits & SET_OPT_HAS_MAX_PREFILL_CHUNK) != 0).then_some(mpc_raw),
        })
    }
}

fn write_reply<W: Write>(
    w: &mut W,
    buf: &mut Vec<u8>,
    seq: u64,
    status: u8,
    value: u64,
    err_msg: &str,
) -> Result<()> {
    let err_bytes = err_msg.as_bytes();
    let err_len = u32::try_from(err_bytes.len()).context("reply error too large")?;
    buf.clear();
    buf.reserve(REPLY_HEADER_LEN + err_bytes.len());
    buf.extend_from_slice(&REPLY_MAGIC);
    buf.push(status);
    buf.push(0);
    buf.extend_from_slice(&err_len.to_le_bytes());
    buf.extend_from_slice(&seq.to_le_bytes());
    buf.extend_from_slice(&value.to_le_bytes());
    buf.extend_from_slice(err_bytes);
    w.write_all(buf)?;
    Ok(())
}

fn parse_reply_from_header<R: Read>(
    r: &mut R,
    hdr: [u8; REPLY_HEADER_LEN],
    err_buf: &mut Vec<u8>,
) -> Result<DecodedReply> {
    if hdr[0..2] != REPLY_MAGIC {
        bail!("invalid TP mirror reply magic {:?}", &hdr[0..2]);
    }
    let status = hdr[2];
    let err_len = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
    if err_len > MAX_MIRROR_FRAME_BYTES {
        bail!("TP mirror reply error length {err_len} exceeds limit");
    }
    let seq = u64::from_le_bytes([
        hdr[8], hdr[9], hdr[10], hdr[11], hdr[12], hdr[13], hdr[14], hdr[15],
    ]);
    let value = u64::from_le_bytes([
        hdr[16], hdr[17], hdr[18], hdr[19], hdr[20], hdr[21], hdr[22], hdr[23],
    ]);
    let outcome = match status {
        REPLY_OK => ReplyOutcome::Value(value),
        REPLY_SLOT_BUSY => ReplyOutcome::SlotBusy,
        REPLY_ERR => {
            err_buf.resize(err_len, 0);
            if err_len > 0 {
                r.read_exact(err_buf)?;
            }
            ReplyOutcome::Err(String::from_utf8_lossy(err_buf).into_owned())
        }
        other => bail!("unknown TP mirror reply status {other}"),
    };
    Ok(DecodedReply { seq, outcome })
}

fn read_reply_blocking<R: Read>(r: &mut R, err_buf: &mut Vec<u8>) -> Result<DecodedReply> {
    let mut hdr = [0u8; REPLY_HEADER_LEN];
    r.read_exact(&mut hdr)
        .context("TP follower closed control connection")?;
    parse_reply_from_header(r, hdr, err_buf)
}

#[cfg(unix)]
fn try_recv_nonblock(stream: &TcpStream, dst: &mut [u8]) -> std::io::Result<Option<usize>> {
    let fd = stream.as_raw_fd();
    loop {
        let rc = unsafe {
            libc::recv(
                fd,
                dst.as_mut_ptr().cast::<libc::c_void>(),
                dst.len(),
                libc::MSG_DONTWAIT,
            )
        };
        if rc >= 0 {
            return Ok(Some(rc as usize));
        }
        let err = std::io::Error::last_os_error();
        match err.kind() {
            ErrorKind::WouldBlock => return Ok(None),
            ErrorKind::Interrupted => continue,
            _ => return Err(err),
        }
    }
}

#[cfg(not(unix))]
fn try_recv_nonblock(_stream: &TcpStream, _dst: &mut [u8]) -> std::io::Result<Option<usize>> {
    Ok(None)
}

pub fn is_slot_busy_err(err: &anyhow::Error) -> bool {
    err.to_string().contains("all concurrent slots busy")
}

fn env_flag(name: &str) -> bool {
    std::env::var(name)
        .ok()
        .is_some_and(|v| matches!(v.trim(), "1" | "true" | "on" | "yes"))
}

pub fn tp_trace_enabled() -> bool {
    static ONCE: OnceLock<bool> = OnceLock::new();
    *ONCE.get_or_init(|| env_flag("PERENCE_MIRROR_TRACE"))
}

pub fn mtp_depth_trace_enabled() -> bool {
    static ONCE: OnceLock<bool> = OnceLock::new();
    *ONCE.get_or_init(|| env_flag("PERENCE_MTP_DEPTH_TRACE"))
}

fn mirror_sync_all() -> bool {
    env_flag("PERENCE_MIRROR_SYNC")
}

fn mirror_sync_every() -> u64 {
    std::env::var("PERENCE_MIRROR_SYNC_EVERY")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(0)
}

fn should_send_select_streams(
    last: Option<Gb10GreenCtxLadder>,
    requested: Gb10GreenCtxLadder,
    tp_size: u32,
) -> bool {
    let effective = if tp_size > 1 {
        Gb10GreenCtxLadder::FullGpu
    } else {
        requested
    };
    last != Some(effective)
}

fn apply_leader_mtp_depth(
    opts: &mut EngineOptions,
    leader_depth: Option<usize>,
) -> Option<(bool, usize)> {
    let ld = leader_depth?.clamp(1, 5);
    let prev = (opts.mtp_adaptive, opts.mtp_depth);
    opts.mtp_adaptive = false;
    opts.mtp_depth = ld;
    Some(prev)
}

fn restore_mtp_depth(opts: &mut EngineOptions, prev: Option<(bool, usize)>) {
    if let Some((adaptive, depth)) = prev {
        opts.mtp_adaptive = adaptive;
        opts.mtp_depth = depth;
    }
}

fn opcode_label(op: u8) -> &'static str {
    match op {
        OP_ALLOC_SLOT => "AllocSlot",
        OP_FREE_SLOT => "FreeSlot",
        OP_RESTORE_CACHED_PREFIX => "RestoreCachedPrefix",
        OP_CHECKPOINT_SLOT_PREFIX => "CheckpointSlotPrefix",
        OP_SELECT_STREAMS => "SelectStreams",
        OP_LAUNCH_PREFILL_CHUNK_ASYNC => "LaunchPrefillChunkAsync",
        OP_POLL_PREFILL_DONE => "PollPrefillDone",
        OP_TAKE_PREFILL_RESULT => "TakePrefillResult",
        OP_STEP_DECODE_WHILE_PREFILL_GPU => "StepDecodeWhilePrefillGpu",
        OP_STEP_MIXED_PREFILL_AND_DECODE_GPU => "StepMixedPrefillAndDecodeGpu",
        OP_PREFILL_RAGGED_BATCH_GPU_EX => "PrefillRaggedBatchGpuEx",
        OP_DECODE_BATCH_GPU => "DecodeBatchGpu",
        OP_DECODE_SPECULATIVE_MTP_C1_GPU => "DecodeSpeculativeMtpC1Gpu",
        OP_DECODE_BATCH_GREEDY => "DecodeBatchGreedy",
        OP_PREFILL_FULL => "PrefillFull",
        OP_CHECK_BNB_LM_HEAD_PARITY => "CheckBnbLmHeadParity",
        OP_SET_OPTS => "SetOpts",
        OP_SHUTDOWN => "Shutdown",
        OP_ALLOC_AND_RESTORE => "AllocAndRestore",
        OP_PREFILL_RAGGED_WITH_IMAGES => "PrefillRaggedWithImages",
        _ => "Unknown",
    }
}

/// Rank-0 client end of the zero-alloc binary follower mirror control channel.
pub struct TpMirror {
    stream: TcpStream,
    seq: u64,
    unacked_count: u64,
    sync_all: bool,
    sync_every: u64,
    send_buf: Vec<u8>,
    pending_buf: Vec<u8>,
    reply_buf: Vec<u8>,
    mirror_failed: Option<String>,
}

impl TpMirror {
    pub fn connect(peer: &str, port: u16) -> Result<Self> {
        let deadline = Instant::now() + Duration::from_secs(180);
        loop {
            match TcpStream::connect((peer, port)) {
                Ok(s) => {
                    s.set_nodelay(true).ok();
                    return Ok(Self {
                        stream: s,
                        seq: 0,
                        unacked_count: 0,
                        sync_all: mirror_sync_all(),
                        sync_every: mirror_sync_every(),
                        send_buf: Vec::with_capacity(4096),
                        pending_buf: Vec::with_capacity(4096),
                        reply_buf: Vec::with_capacity(256),
                        mirror_failed: None,
                    });
                }
                Err(e) => {
                    if Instant::now() >= deadline {
                        return Err(anyhow::anyhow!(
                            "failed to connect TP follower control channel at {peer}:{port}: {e}"
                        ));
                    }
                    std::thread::sleep(Duration::from_millis(250));
                }
            }
        }
    }

    pub fn is_failed(&self) -> bool {
        self.mirror_failed.is_some()
    }

    fn ensure_ok(&self) -> Result<()> {
        if let Some(ref e) = self.mirror_failed {
            bail!("TP mirror channel failed: {e}");
        }
        Ok(())
    }

    fn record_failure(&mut self, msg: String) -> anyhow::Error {
        self.mirror_failed = Some(msg.clone());
        anyhow::anyhow!(msg)
    }

    fn drain_async_errors(&mut self) -> Result<()> {
        self.ensure_ok()?;
        let mut hdr = [0u8; REPLY_HEADER_LEN];
        loop {
            match try_recv_nonblock(&self.stream, &mut hdr) {
                Ok(None) => return Ok(()),
                Ok(Some(0)) => {
                    return Err(
                        self.record_failure("TP follower closed control connection".to_string())
                    );
                }
                Ok(Some(n)) => {
                    if n < REPLY_HEADER_LEN
                        && let Err(e) = self.stream.read_exact(&mut hdr[n..])
                    {
                        return Err(self.record_failure(format!(
                            "TP follower partial reply read failed: {e}"
                        )));
                    }
                    let reply = match parse_reply_from_header(
                        &mut self.stream,
                        hdr,
                        &mut self.reply_buf,
                    ) {
                        Ok(r) => r,
                        Err(e) => {
                            return Err(self.record_failure(format!(
                                "TP follower async reply decode failed: {e}"
                            )));
                        }
                    };
                    if let ReplyOutcome::Err(msg) = reply.outcome {
                        return Err(self.record_failure(format!(
                            "TP follower error (seq={}): {msg}",
                            reply.seq
                        )));
                    }
                }
                Err(e) => {
                    return Err(
                        self.record_failure(format!("TP follower socket error: {e}"))
                    );
                }
            }
        }
    }

    fn next_seq_and_flags(&mut self, require_ack: bool) -> (u64, u8, bool) {
        self.seq = self.seq.wrapping_add(1);
        let periodic = self.sync_every > 0 && self.unacked_count.saturating_add(1) >= self.sync_every;
        let ack = require_ack || self.sync_all || periodic;
        let flags = if ack { FLAG_ACK_REQUIRED } else { 0 };
        if ack {
            self.unacked_count = 0;
        } else {
            self.unacked_count = self.unacked_count.saturating_add(1);
        }
        (self.seq, flags, ack)
    }

    fn flush_pending(&mut self) -> Result<()> {
        self.ensure_ok()?;
        if self.pending_buf.is_empty() {
            return Ok(());
        }
        let res = self.stream.write_all(&self.pending_buf);
        self.pending_buf.clear();
        if let Err(e) = res {
            return Err(self.record_failure(format!("TP mirror send failed: {e}")));
        }
        Ok(())
    }

    fn flush_send_buf(&mut self, seq: u64, opcode: u8, ack: bool) -> Result<()> {
        if tp_trace_enabled() {
            tracing::info!(
                rank = 0,
                seq,
                cmd = opcode_label(opcode),
                bytes = self.send_buf.len(),
                coalesced_bytes = self.pending_buf.len(),
                ack,
                "TP_TRACE send"
            );
        }
        let res = if self.pending_buf.is_empty() {
            self.stream.write_all(&self.send_buf)
        } else {
            self.pending_buf.extend_from_slice(&self.send_buf);
            let r = self.stream.write_all(&self.pending_buf);
            self.pending_buf.clear();
            r
        };
        if let Err(e) = res {
            return Err(self.record_failure(format!("TP mirror send failed: {e}")));
        }
        Ok(())
    }

    fn queue_fire_and_forget(
        &mut self,
        opcode: u8,
        encode: impl FnOnce(&mut Vec<u8>, u64, u8) -> Result<()>,
    ) -> Result<()> {
        self.ensure_ok()?;
        let (seq, flags, ack) = self.next_seq_and_flags(false);
        encode(&mut self.send_buf, seq, flags)?;
        if ack {
            self.drain_async_errors()?;
            self.flush_send_buf(seq, opcode, true)?;
            let _ = self.recv_reply_for_seq(seq)?;
            return Ok(());
        }
        if tp_trace_enabled() {
            tracing::info!(
                rank = 0,
                seq,
                cmd = opcode_label(opcode),
                bytes = self.send_buf.len(),
                "TP_TRACE queue"
            );
        }
        self.pending_buf.extend_from_slice(&self.send_buf);
        if self.pending_buf.len() >= PENDING_FLUSH_THRESHOLD_BYTES {
            self.flush_pending()?;
        }
        Ok(())
    }

    fn queue_free_slot(&mut self, slot: usize) -> Result<()> {
        self.queue_fire_and_forget(OP_FREE_SLOT, |buf, seq, flags| {
            encode_free_slot(buf, seq, flags, slot)
        })
    }

    fn queue_select_streams(&mut self, ladder: Gb10GreenCtxLadder) -> Result<()> {
        self.queue_fire_and_forget(OP_SELECT_STREAMS, |buf, seq, flags| {
            encode_select_streams(buf, seq, flags, ladder)
        })
    }

    fn recv_reply_for_seq(&mut self, expected_seq: u64) -> Result<ReplyOutcome> {
        loop {
            let reply = match read_reply_blocking(&mut self.stream, &mut self.reply_buf) {
                Ok(r) => r,
                Err(e) => {
                    return Err(self.record_failure(format!("TP follower reply failed: {e}")));
                }
            };
            if tp_trace_enabled() {
                tracing::info!(
                    rank = 0,
                    seq = reply.seq,
                    expected_seq,
                    ok = matches!(reply.outcome, ReplyOutcome::Value(_)),
                    "TP_TRACE reply"
                );
            }
            if let ReplyOutcome::Err(msg) = reply.outcome {
                return Err(self.record_failure(format!(
                    "TP follower error (seq={}): {msg}",
                    reply.seq
                )));
            }
            if reply.seq == expected_seq {
                return Ok(reply.outcome);
            }
        }
    }

    fn send_pipelined_with<R>(
        &mut self,
        opcode: u8,
        require_ack: bool,
        encode: impl FnOnce(&mut Vec<u8>, u64, u8) -> Result<()>,
        local: impl FnOnce() -> Result<R>,
    ) -> Result<R> {
        self.drain_async_errors()?;
        let (seq, flags, ack) = self.next_seq_and_flags(require_ack);
        encode(&mut self.send_buf, seq, flags)?;
        self.flush_send_buf(seq, opcode, ack)?;
        let res = local();
        let reply_res = if ack {
            self.recv_reply_for_seq(seq).map(|_| ())
        } else {
            Ok(())
        };
        match (res, reply_res) {
            (Ok(v), Ok(())) => Ok(v),
            (Ok(_), Err(e)) => Err(e),
            (Err(e), _) => Err(e),
        }
    }

    fn alloc_slot_with(&mut self, local: impl FnOnce() -> Result<usize>) -> Result<usize> {
        self.drain_async_errors()?;
        let (seq, flags, _) = self.next_seq_and_flags(true);
        encode_empty(&mut self.send_buf, OP_ALLOC_SLOT, seq, flags)?;
        self.flush_send_buf(seq, OP_ALLOC_SLOT, true)?;
        let res = local();
        let reply = self.recv_reply_for_seq(seq);
        match (res, reply) {
            (Ok(local_slot), Ok(ReplyOutcome::Value(remote_slot))) => {
                if local_slot as u64 != remote_slot {
                    return Err(self.record_failure(format!(
                        "TP slot allocation desync: rank0={local_slot} rank1={remote_slot}"
                    )));
                }
                Ok(local_slot)
            }
            (Err(local_err), Ok(ReplyOutcome::SlotBusy)) => {
                if is_slot_busy_err(&local_err) {
                    Err(local_err)
                } else {
                    Err(self.record_failure(format!(
                        "TP slot allocation error mismatch: rank0={local_err} rank1=slot_busy"
                    )))
                }
            }
            (Ok(local_slot), Ok(ReplyOutcome::SlotBusy)) => Err(self.record_failure(format!(
                "TP slot allocation desync: rank0={local_slot} rank1=slot_busy"
            ))),
            (Err(local_err), Ok(ReplyOutcome::Value(remote_slot))) => {
                Err(self.record_failure(format!(
                    "TP slot allocation desync: rank0_err={local_err} rank1={remote_slot}"
                )))
            }
            (_, Ok(ReplyOutcome::Err(msg))) => {
                Err(self.record_failure(format!("TP follower error: {msg}")))
            }
            (Ok(_), Err(e)) => Err(e),
            (Err(e), Err(_)) => Err(e),
        }
    }

    fn alloc_and_restore_with<C>(
        &mut self,
        ctx: &mut C,
        prompt_tokens: &[u32],
        local: impl FnOnce(&mut C) -> Result<(usize, usize)>,
        on_local_err_cleanup: impl FnOnce(&mut C, usize),
    ) -> Result<(usize, usize)> {
        self.drain_async_errors()?;
        let wire_tokens = truncate_prefix_match_tokens(prompt_tokens, MAX_CACHED_PREFIX_TOKENS);
        let (seq, flags, _) = self.next_seq_and_flags(true);
        encode_alloc_and_restore(&mut self.send_buf, seq, flags, wire_tokens)?;
        self.flush_send_buf(seq, OP_ALLOC_AND_RESTORE, true)?;
        let res = local(ctx);
        let reply = self.recv_reply_for_seq(seq);
        match (res, reply) {
            (Ok((local_slot, local_n)), Ok(ReplyOutcome::Value(packed))) => {
                let (remote_slot, remote_n) = unpack_alloc_and_restore_reply(packed);
                if local_slot != remote_slot || local_n != remote_n {
                    return Err(self.record_failure(format!(
                        "TP alloc/restore desync: rank0=({local_slot},{local_n}) rank1=({remote_slot},{remote_n})"
                    )));
                }
                Ok((local_slot, local_n))
            }
            (Err(local_err), Ok(ReplyOutcome::SlotBusy)) => {
                if is_slot_busy_err(&local_err) {
                    Err(local_err)
                } else {
                    Err(self.record_failure(format!(
                        "TP alloc/restore error mismatch: rank0={local_err} rank1=slot_busy"
                    )))
                }
            }
            (Ok((local_slot, _)), Ok(ReplyOutcome::SlotBusy)) => {
                on_local_err_cleanup(ctx, local_slot);
                Err(self.record_failure(format!(
                    "TP alloc/restore desync: rank0_slot={local_slot} rank1=slot_busy"
                )))
            }
            (Err(local_err), Ok(ReplyOutcome::Value(packed))) => {
                let (remote_slot, remote_n) = unpack_alloc_and_restore_reply(packed);
                Err(self.record_failure(format!(
                    "TP alloc/restore desync: rank0_err={local_err} rank1=({remote_slot},{remote_n})"
                )))
            }
            (Ok((local_slot, _)), Ok(ReplyOutcome::Err(msg))) => {
                on_local_err_cleanup(ctx, local_slot);
                Err(self.record_failure(format!("TP follower error: {msg}")))
            }
            (Err(e), Ok(ReplyOutcome::Err(msg))) => {
                Err(self.record_failure(format!("TP follower error ({e}): {msg}")))
            }
            (Ok((local_slot, _)), Err(e)) => {
                on_local_err_cleanup(ctx, local_slot);
                Err(e)
            }
            (Err(e), Err(_)) => Err(e),
        }
    }

    fn restore_cached_prefix_with(
        &mut self,
        slot: usize,
        prompt_tokens: &[u32],
        local: impl FnOnce() -> Result<usize>,
    ) -> Result<usize> {
        self.drain_async_errors()?;
        let wire_tokens = truncate_prefix_match_tokens(prompt_tokens, MAX_CACHED_PREFIX_TOKENS);
        let (seq, flags, _) = self.next_seq_and_flags(true);
        encode_slot_tokens(
            &mut self.send_buf,
            OP_RESTORE_CACHED_PREFIX,
            seq,
            flags,
            slot,
            wire_tokens,
        )?;
        self.flush_send_buf(seq, OP_RESTORE_CACHED_PREFIX, true)?;
        let res = local();
        let reply = self.recv_reply_for_seq(seq);
        match (res, reply) {
            (Ok(local_n), Ok(ReplyOutcome::Value(remote_n))) => {
                if local_n as u64 != remote_n {
                    return Err(self.record_failure(format!(
                        "TP prefix restore desync: slot={slot} rank0={local_n} rank1={remote_n}"
                    )));
                }
                Ok(local_n)
            }
            (Ok(_), Ok(_)) => Err(self.record_failure(
                "unexpected reply outcome for RestoreCachedPrefix".to_string(),
            )),
            (Ok(_), Err(e)) => Err(e),
            (Err(e), _) => Err(e),
        }
    }

    #[cfg(test)]
    fn send_decode_batch_greedy(
        &mut self,
        pairs: &[(usize, u32)],
        use_decode_stream: bool,
    ) -> Result<()> {
        self.send_pipelined_with(
            OP_DECODE_BATCH_GREEDY,
            false,
            |buf, seq, flags| encode_decode_batch_greedy(buf, seq, flags, pairs, use_decode_stream),
            || Ok(()),
        )
    }

    fn notify_sync(
        &mut self,
        opcode: u8,
        encode: impl FnOnce(&mut Vec<u8>, u64, u8) -> Result<()>,
    ) -> Result<()> {
        self.drain_async_errors()?;
        let (seq, flags, _) = self.next_seq_and_flags(true);
        encode(&mut self.send_buf, seq, flags)?;
        self.flush_send_buf(seq, opcode, true)?;
        let _ = self.recv_reply_for_seq(seq)?;
        Ok(())
    }
}

/// Follower (rank 1) single-threaded mirror loop. Pins itself to `gpu_cpu`
/// before binding CUDA context, listens on `bind_ip:port`, executes each
/// mirrored engine call in FIFO order with zero per-step heap allocations, and
/// replies only when `FLAG_ACK_REQUIRED` is set or an error occurs.
pub fn run_follower_loop(
    engine: &mut NemoChonkGpuEngine,
    bind_ip: Option<&str>,
    port: u16,
    gpu_cpu: Option<usize>,
) -> Result<()> {
    if let Some(cpu) = gpu_cpu
        && crate::scheduler::pin_current_thread_to_cpus(&[cpu])
    {
        tracing::info!(cpu, "pinned TP follower GPU thread");
    }
    engine.bind_current_thread()?;
    let host = match bind_ip.map(str::trim) {
        Some(h) if !h.is_empty() && h != "0.0.0.0" && h != "auto" => h,
        _ => "0.0.0.0",
    };
    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr)
        .with_context(|| format!("TP follower failed to bind control listener {addr}"))?;
    tracing::info!(%addr, "TP follower mirror listener ready");
    let (mut stream, peer) = listener.accept().context("TP follower accept failed")?;
    stream.set_nodelay(true).ok();
    tracing::info!(?peer, "TP follower connected to leader");

    let mut reader = std::io::BufReader::with_capacity(
        FOLLOWER_READ_BUF_BYTES,
        stream
            .try_clone()
            .context("clone TP follower TCP stream for buffered reader")?,
    );
    let mut dec = FollowerDecoder::new();
    let mut reply_buf = Vec::with_capacity(256);
    let mut last_stream_ladder: Option<Gb10GreenCtxLadder> = None;

    loop {
        let hdr = match dec.read_cmd(&mut reader) {
            Ok(Some(h)) => h,
            Ok(None) => {
                tracing::info!("TP follower control channel EOF; exiting");
                break;
            }
            Err(e) => {
                tracing::error!(error = %e, "TP follower control read error; exiting");
                break;
            }
        };
        let ack_requested = (hdr.flags & FLAG_ACK_REQUIRED) != 0;
        let cmd_t0 = Instant::now();
        if tp_trace_enabled() {
            tracing::info!(
                rank = 1,
                seq = hdr.seq,
                cmd = opcode_label(hdr.opcode),
                ack = ack_requested,
                "TP_TRACE recv"
            );
        }

        let mut shutdown = false;
        let exec: Result<(u8, u64)> = match hdr.opcode {
            OP_ALLOC_SLOT => match engine.alloc_slot() {
                Ok(slot) => Ok((REPLY_OK, slot as u64)),
                Err(e) if is_slot_busy_err(&e) => Ok((REPLY_SLOT_BUSY, 0)),
                Err(e) => Err(e),
            },
            OP_ALLOC_AND_RESTORE => dec.decode_tokens().and_then(|()| match engine.alloc_slot() {
                Ok(slot) => match engine.restore_cached_prefix(slot, &dec.tokens) {
                    Ok(restored) => Ok((REPLY_OK, pack_alloc_and_restore_reply(slot, restored)?)),
                    Err(e) => {
                        engine.free_slot(slot);
                        Err(e)
                    }
                },
                Err(e) if is_slot_busy_err(&e) => Ok((REPLY_SLOT_BUSY, 0)),
                Err(e) => Err(e),
            }),
            OP_FREE_SLOT => dec.decode_slot().map(|slot| {
                engine.free_slot(slot);
                (REPLY_OK, 0)
            }),
            OP_RESTORE_CACHED_PREFIX => dec.decode_slot_tokens().and_then(|slot| {
                let restored = engine.restore_cached_prefix(slot, &dec.tokens)?;
                Ok((REPLY_OK, restored as u64))
            }),
            OP_CHECKPOINT_SLOT_PREFIX => dec.decode_slot_tokens().and_then(|slot| {
                engine.checkpoint_slot_prefix(slot, &dec.tokens)?;
                Ok((REPLY_OK, 0))
            }),
            OP_SELECT_STREAMS => dec.decode_select_streams().map(|ladder| {
                if should_send_select_streams(last_stream_ladder, ladder, engine.opts.tp_size) {
                    let _ = engine.select_streams(ladder);
                    last_stream_ladder = Some(if engine.opts.tp_size > 1 {
                        Gb10GreenCtxLadder::FullGpu
                    } else {
                        ladder
                    });
                }
                (REPLY_OK, 0)
            }),
            OP_LAUNCH_PREFILL_CHUNK_ASYNC => dec.decode_launch_prefill_async().and_then(
                |(ladder, slot, sample)| {
                    last_stream_ladder = None;
                    engine.launch_prefill_chunk_async(ladder, slot, &dec.tokens, sample)?;
                    Ok((REPLY_OK, 0))
                },
            ),
            OP_POLL_PREFILL_DONE => engine.poll_prefill_done().map(|_| (REPLY_OK, 0)),
            OP_TAKE_PREFILL_RESULT => {
                last_stream_ladder = None;
                engine.take_prefill_result().map(|_| (REPLY_OK, 0))
            }
            OP_STEP_DECODE_WHILE_PREFILL_GPU => dec
                .decode_step_decode_while_prefill()
                .and_then(|ladder| {
                    last_stream_ladder = None;
                    engine.step_decode_while_prefill_gpu(ladder, &dec.pairs, &dec.samples)?;
                    Ok((REPLY_OK, 0))
                }),
            OP_STEP_MIXED_PREFILL_AND_DECODE_GPU => dec
                .decode_step_mixed_prefill_and_decode()
                .and_then(|(ladder, p_slot, p_sample)| {
                    last_stream_ladder = None;
                    engine.step_mixed_prefill_and_decode_gpu(
                        ladder,
                        p_slot,
                        &dec.tokens,
                        p_sample,
                        &dec.pairs,
                        &dec.samples,
                    )?;
                    Ok((REPLY_OK, 0))
                }),
            OP_PREFILL_RAGGED_BATCH_GPU_EX => dec.decode_prefill_ragged().and_then(|skip_mtp| {
                last_stream_ladder = None;
                if dec.chunk_meta.len() == 1 {
                    let (slot, start, end, sample) = dec.chunk_meta[0];
                    let single: [(usize, &[u32], Option<GpuSampleReq>); 1] =
                        [(slot, &dec.flat_tokens[start..end], sample)];
                    engine.prefill_ragged_batch_gpu_ex(&single, skip_mtp)?;
                } else {
                    let refs: Vec<(usize, &[u32], Option<GpuSampleReq>)> = dec
                        .chunk_meta
                        .iter()
                        .map(|&(slot, start, end, sample)| {
                            (slot, &dec.flat_tokens[start..end], sample)
                        })
                        .collect();
                    engine.prefill_ragged_batch_gpu_ex(&refs, skip_mtp)?;
                }
                Ok((REPLY_OK, 0))
            }),
            OP_PREFILL_RAGGED_WITH_IMAGES => {
                dec.decode_prefill_ragged_with_images().and_then(|skip_mtp| {
                    last_stream_ladder = None;
                    let refs: Vec<(usize, &[u32], Option<GpuSampleReq>, Option<&ChunkImageEmbeds>)> =
                        dec.chunk_meta
                            .iter()
                            .zip(dec.chunk_images.iter())
                            .map(|(&(slot, start, end, sample), img_opt)| {
                                (
                                    slot,
                                    &dec.flat_tokens[start..end],
                                    sample,
                                    img_opt.as_ref(),
                                )
                            })
                            .collect();
                    engine.prefill_ragged_batch_with_images(&refs, skip_mtp)?;
                    dec.chunk_images.clear();
                    Ok((REPLY_OK, 0))
                })
            }
            OP_DECODE_BATCH_GPU => dec.decode_batch_gpu().and_then(|(use_dec, has_samples)| {
                let s = has_samples.then_some(dec.samples.as_slice());
                engine.decode_batch_gpu(&dec.pairs, s, use_dec)?;
                Ok((REPLY_OK, 0))
            }),
            OP_DECODE_SPECULATIVE_MTP_C1_GPU => dec.decode_mtp_c1().and_then(
                |(slot, cur_token, sample, leader_depth)| {
                    let log_depth =
                        mtp_depth_trace_enabled() || tracing::enabled!(tracing::Level::DEBUG);
                    if log_depth {
                        let natural = engine.choose_mtp_depth(slot);
                        if let Some(ld) = leader_depth
                            && ld != natural
                        {
                            tracing::debug!(
                                rank = 1,
                                seq = hdr.seq,
                                slot,
                                leader_depth = ld,
                                follower_depth = natural,
                                "TP follower MTP depth overridden by leader"
                            );
                            if mtp_depth_trace_enabled() {
                                tracing::info!(
                                    rank = 1,
                                    seq = hdr.seq,
                                    slot,
                                    leader_depth = ld,
                                    follower_depth = natural,
                                    "TP_DEPTH_OVERRIDE"
                                );
                            }
                        }
                        if mtp_depth_trace_enabled() {
                            tracing::info!(
                                rank = 1,
                                seq = hdr.seq,
                                slot,
                                chosen_depth = natural,
                                "TP_TRACE mtp_c1_choose"
                            );
                        }
                    }
                    let prev = apply_leader_mtp_depth(&mut engine.opts, leader_depth);
                    if let Some(ld) = leader_depth {
                        let forced = engine.choose_mtp_depth(slot);
                        if forced != ld {
                            tracing::warn!(
                                rank = 1,
                                seq = hdr.seq,
                                slot,
                                leader_depth = ld,
                                forced_depth = forced,
                                "TP follower could not force leader MTP depth"
                            );
                        }
                    }
                    let res = engine
                        .decode_speculative_mtp_c1_gpu(slot, cur_token, sample)
                        .map(|_| (REPLY_OK, 0));
                    restore_mtp_depth(&mut engine.opts, prev);
                    res
                },
            ),
            OP_DECODE_BATCH_GREEDY => dec.decode_batch_greedy().and_then(|use_dec| {
                engine.decode_batch_greedy(&dec.pairs, use_dec)?;
                Ok((REPLY_OK, 0))
            }),
            OP_PREFILL_FULL => dec.decode_slot_tokens().and_then(|slot| {
                last_stream_ladder = None;
                engine.prefill_full(slot, &dec.tokens)?;
                Ok((REPLY_OK, 0))
            }),
            OP_CHECK_BNB_LM_HEAD_PARITY => {
                engine.check_bnb_lm_head_parity().map(|_| (REPLY_OK, 0))
            }
            OP_SET_OPTS => dec.decode_set_opts().map(|opts| {
                engine.opts.mtp_enabled = opts.mtp_enabled;
                engine.opts.mtp_adaptive = opts.mtp_adaptive;
                engine.opts.mtp_depth = opts.mtp_depth;
                engine.opts.draft_shortlist_vocab = opts.draft_shortlist_vocab;
                engine.opts.mtp_use_fp8_lm_head = opts.mtp_use_fp8_lm_head;
                if let Some(chunk) = opts.max_prefill_chunk {
                    engine.opts.max_prefill_chunk = chunk;
                }
                (REPLY_OK, 0)
            }),
            OP_SHUTDOWN => {
                shutdown = true;
                Ok((REPLY_OK, 0))
            }
            other => Err(anyhow::anyhow!("unknown TP mirror opcode {other}")),
        };

        if tp_trace_enabled() {
            tracing::info!(
                rank = 1,
                seq = hdr.seq,
                cmd = opcode_label(hdr.opcode),
                ok = exec.is_ok(),
                elapsed_ms = cmd_t0.elapsed().as_secs_f64() * 1000.0,
                "TP_TRACE done"
            );
        }

        match exec {
            Ok((status, value)) => {
                if ack_requested
                    && let Err(e) = write_reply(&mut stream, &mut reply_buf, hdr.seq, status, value, "")
                {
                    tracing::error!(error = %e, "TP follower failed to send reply");
                    break;
                }
            }
            Err(e) => {
                let msg = e.to_string();
                tracing::error!(error = %msg, seq = hdr.seq, cmd = opcode_label(hdr.opcode), "TP follower command failed");
                if let Err(we) =
                    write_reply(&mut stream, &mut reply_buf, hdr.seq, REPLY_ERR, 0, &msg)
                {
                    tracing::error!(error = %we, "TP follower failed to send error reply");
                    break;
                }
            }
        }
        if shutdown {
            tracing::info!("TP follower received Shutdown");
            break;
        }
    }
    Ok(())
}

/// Wrapper around `NemoChonkGpuEngine` that transparently mirrors mutating
/// calls to the rank-1 follower when a `TpMirror` is attached.
pub struct EngineRunner {
    pub engine: NemoChonkGpuEngine,
    pub mirror: Option<TpMirror>,
    mirror_failed: Option<String>,
    last_stream_ladder: Option<Gb10GreenCtxLadder>,
}

impl Deref for EngineRunner {
    type Target = NemoChonkGpuEngine;
    fn deref(&self) -> &Self::Target {
        &self.engine
    }
}

impl EngineRunner {
    pub fn new(engine: NemoChonkGpuEngine, mirror: Option<TpMirror>) -> Self {
        Self {
            engine,
            mirror,
            mirror_failed: None,
            last_stream_ladder: None,
        }
    }

    pub fn is_mirror_failed(&self) -> bool {
        self.mirror_failed.is_some()
            || self.mirror.as_ref().is_some_and(TpMirror::is_failed)
    }

    fn sync_mirror_err<R>(&mut self, res: Result<R>) -> Result<R> {
        if let Some(ref m) = self.mirror
            && let Some(ref e) = m.mirror_failed
        {
            self.mirror_failed = Some(e.clone());
        }
        res
    }

    fn ensure_mirror_ok(&self) -> Result<()> {
        if let Some(ref e) = self.mirror_failed {
            bail!("TP mirror channel failed: {e}");
        }
        if let Some(ref m) = self.mirror {
            m.ensure_ok()?;
        }
        Ok(())
    }

    pub fn update_opts(&mut self, f: impl FnOnce(&mut EngineOptions)) -> Result<()> {
        f(&mut self.engine.opts);
        let o = &self.engine.opts;
        let opts = SetOptsWire {
            mtp_enabled: o.mtp_enabled,
            mtp_adaptive: o.mtp_adaptive,
            mtp_depth: o.mtp_depth,
            draft_shortlist_vocab: o.draft_shortlist_vocab,
            mtp_use_fp8_lm_head: o.mtp_use_fp8_lm_head,
            max_prefill_chunk: Some(o.max_prefill_chunk),
        };
        if let Some(ref mut m) = self.mirror {
            let r = m.notify_sync(OP_SET_OPTS, |buf, seq, flags| {
                encode_set_opts(buf, seq, flags, opts)
            });
            return self.sync_mirror_err(r);
        }
        Ok(())
    }

    pub fn shutdown_follower(&mut self) -> Result<()> {
        if self.mirror.is_some() {
            self.ensure_mirror_ok()?;
            let res = match self.mirror.as_mut() {
                Some(m) => m.notify_sync(OP_SHUTDOWN, |buf, seq, flags| {
                    encode_empty(buf, OP_SHUTDOWN, seq, flags)
                }),
                None => Ok(()),
            };
            self.mirror = None;
            res
        } else {
            Ok(())
        }
    }

    pub fn into_parts(self) -> (NemoChonkGpuEngine, Option<TpMirror>) {
        (self.engine, self.mirror)
    }

    pub fn bind_current_thread(&self) -> Result<()> {
        self.engine.bind_current_thread()
    }

    pub fn flush_mirror(&mut self) {
        if let Some(ref mut m) = self.mirror
            && self.mirror_failed.is_none()
            && let Err(e) = m.flush_pending()
        {
            self.mirror_failed = Some(e.to_string());
            tracing::error!(error = %e, "TP mirror flush failed");
        }
    }

    pub fn alloc_and_restore_prefix(&mut self, prompt_tokens: &[u32]) -> Result<(usize, usize)> {
        if let Some(ref mut m) = self.mirror {
            if let Some(ref e) = self.mirror_failed {
                bail!("TP mirror channel failed: {e}");
            }
            let r = m.alloc_and_restore_with(
                &mut self.engine,
                prompt_tokens,
                |engine| {
                    let slot = engine.alloc_slot()?;
                    match engine.restore_cached_prefix(slot, prompt_tokens) {
                        Ok(n) => Ok((slot, n)),
                        Err(e) => {
                            engine.free_slot(slot);
                            Err(e)
                        }
                    }
                },
                |engine, slot| engine.free_slot(slot),
            );
            return self.sync_mirror_err(r);
        }
        let slot = self.engine.alloc_slot()?;
        match self.engine.restore_cached_prefix(slot, prompt_tokens) {
            Ok(n) => Ok((slot, n)),
            Err(e) => {
                self.engine.free_slot(slot);
                Err(e)
            }
        }
    }

    pub fn alloc_slot(&mut self) -> Result<usize> {
        if let Some(ref mut m) = self.mirror {
            if let Some(ref e) = self.mirror_failed {
                bail!("TP mirror channel failed: {e}");
            }
            let r = m.alloc_slot_with(|| self.engine.alloc_slot());
            return self.sync_mirror_err(r);
        }
        self.engine.alloc_slot()
    }

    pub fn free_slot(&mut self, slot: usize) {
        if let Some(ref mut m) = self.mirror
            && self.mirror_failed.is_none()
        {
            let r = m.queue_free_slot(slot);
            self.engine.free_slot(slot);
            if let Err(e) = self.sync_mirror_err(r) {
                tracing::error!(error = %e, slot, "TP mirror FreeSlot failed");
            }
            return;
        }
        self.engine.free_slot(slot);
    }

    pub fn restore_cached_prefix(
        &mut self,
        slot: usize,
        prompt_tokens: &[u32],
    ) -> Result<usize> {
        if let Some(ref mut m) = self.mirror {
            if let Some(ref e) = self.mirror_failed {
                bail!("TP mirror channel failed: {e}");
            }
            let r = m.restore_cached_prefix_with(slot, prompt_tokens, || {
                self.engine.restore_cached_prefix(slot, prompt_tokens)
            });
            return self.sync_mirror_err(r);
        }
        self.engine.restore_cached_prefix(slot, prompt_tokens)
    }

    pub fn checkpoint_slot_prefix(&mut self, slot: usize, prompt_tokens: &[u32]) -> Result<()> {
        if let Some(ref mut m) = self.mirror {
            if let Some(ref e) = self.mirror_failed {
                bail!("TP mirror channel failed: {e}");
            }
            let r = m.send_pipelined_with(
                OP_CHECKPOINT_SLOT_PREFIX,
                false,
                |buf, seq, flags| {
                    encode_slot_tokens(buf, OP_CHECKPOINT_SLOT_PREFIX, seq, flags, slot, prompt_tokens)
                },
                || self.engine.checkpoint_slot_prefix(slot, prompt_tokens),
            );
            return self.sync_mirror_err(r);
        }
        self.engine.checkpoint_slot_prefix(slot, prompt_tokens)
    }

    pub fn select_streams(&mut self, ladder: Gb10GreenCtxLadder) {
        if !should_send_select_streams(self.last_stream_ladder, ladder, self.engine.opts.tp_size) {
            return;
        }
        let effective = if self.engine.opts.tp_size > 1 {
            Gb10GreenCtxLadder::FullGpu
        } else {
            ladder
        };
        if let Some(ref mut m) = self.mirror {
            if let Some(ref e) = self.mirror_failed {
                tracing::error!(error = %e, "TP mirror SelectStreams skipped after failure");
                let _ = self.engine.select_streams(ladder);
                self.last_stream_ladder = Some(effective);
                return;
            }
            let r = m.queue_select_streams(ladder);
            let _ = self.engine.select_streams(ladder);
            if let Err(e) = self.sync_mirror_err(r) {
                tracing::error!(error = %e, "TP mirror SelectStreams failed");
            }
        } else {
            let _ = self.engine.select_streams(ladder);
        }
        self.last_stream_ladder = Some(effective);
    }

    pub fn launch_prefill_chunk_async(
        &mut self,
        ladder: Gb10GreenCtxLadder,
        prefill_slot: usize,
        prefill_tokens: &[u32],
        prefill_final_sample: Option<GpuSampleReq>,
    ) -> Result<()> {
        self.last_stream_ladder = None;
        if let Some(ref mut m) = self.mirror {
            if let Some(ref e) = self.mirror_failed {
                bail!("TP mirror channel failed: {e}");
            }
            let r = m.send_pipelined_with(
                OP_LAUNCH_PREFILL_CHUNK_ASYNC,
                false,
                |buf, seq, flags| {
                    encode_launch_prefill_async(
                        buf,
                        seq,
                        flags,
                        ladder,
                        prefill_slot,
                        prefill_tokens,
                        prefill_final_sample,
                    )
                },
                || {
                    self.engine.launch_prefill_chunk_async(
                        ladder,
                        prefill_slot,
                        prefill_tokens,
                        prefill_final_sample,
                    )
                },
            );
            return self.sync_mirror_err(r);
        }
        self.engine
            .launch_prefill_chunk_async(ladder, prefill_slot, prefill_tokens, prefill_final_sample)
    }

    /// Rank-0 local non-blocking event query; rank 1's completion is awaited
    /// in FIFO order when `take_prefill_result` runs, avoiding a per-step TCP
    /// round-trip during concurrent prefill+decode.
    pub fn poll_prefill_done(&self) -> Result<bool> {
        self.engine.poll_prefill_done()
    }

    pub fn take_prefill_result(&mut self) -> Result<Option<(usize, usize, Option<u32>)>> {
        self.last_stream_ladder = None;
        if let Some(ref mut m) = self.mirror {
            if let Some(ref e) = self.mirror_failed {
                bail!("TP mirror channel failed: {e}");
            }
            let r = m.send_pipelined_with(
                OP_TAKE_PREFILL_RESULT,
                false,
                |buf, seq, flags| encode_empty(buf, OP_TAKE_PREFILL_RESULT, seq, flags),
                || self.engine.take_prefill_result(),
            );
            return self.sync_mirror_err(r);
        }
        self.engine.take_prefill_result()
    }

    pub fn step_decode_while_prefill_gpu(
        &mut self,
        ladder: Gb10GreenCtxLadder,
        decode_slot_tokens: &[(usize, u32)],
        decode_samples: &[GpuSampleReq],
    ) -> Result<Vec<u32>> {
        self.last_stream_ladder = None;
        if let Some(ref mut m) = self.mirror {
            if let Some(ref e) = self.mirror_failed {
                bail!("TP mirror channel failed: {e}");
            }
            let r = m.send_pipelined_with(
                OP_STEP_DECODE_WHILE_PREFILL_GPU,
                false,
                |buf, seq, flags| {
                    encode_step_decode_while_prefill(
                        buf,
                        seq,
                        flags,
                        ladder,
                        decode_slot_tokens,
                        decode_samples,
                    )
                },
                || {
                    self.engine
                        .step_decode_while_prefill_gpu(ladder, decode_slot_tokens, decode_samples)
                },
            );
            return self.sync_mirror_err(r);
        }
        self.engine
            .step_decode_while_prefill_gpu(ladder, decode_slot_tokens, decode_samples)
    }

    pub fn step_mixed_prefill_and_decode_gpu(
        &mut self,
        ladder: Gb10GreenCtxLadder,
        prefill_slot: usize,
        prefill_tokens: &[u32],
        prefill_final_sample: Option<GpuSampleReq>,
        decode_slot_tokens: &[(usize, u32)],
        decode_samples: &[GpuSampleReq],
    ) -> Result<(Option<u32>, Vec<u32>)> {
        self.last_stream_ladder = None;
        if let Some(ref mut m) = self.mirror {
            if let Some(ref e) = self.mirror_failed {
                bail!("TP mirror channel failed: {e}");
            }
            let r = m.send_pipelined_with(
                OP_STEP_MIXED_PREFILL_AND_DECODE_GPU,
                false,
                |buf, seq, flags| {
                    encode_step_mixed_prefill_and_decode(
                        buf,
                        seq,
                        flags,
                        MixedStepWire {
                            ladder,
                            prefill_slot,
                            prefill_tokens,
                            prefill_final_sample,
                            pairs: decode_slot_tokens,
                            samples: decode_samples,
                        },
                    )
                },
                || {
                    self.engine.step_mixed_prefill_and_decode_gpu(
                        ladder,
                        prefill_slot,
                        prefill_tokens,
                        prefill_final_sample,
                        decode_slot_tokens,
                        decode_samples,
                    )
                },
            );
            return self.sync_mirror_err(r);
        }
        self.engine.step_mixed_prefill_and_decode_gpu(
            ladder,
            prefill_slot,
            prefill_tokens,
            prefill_final_sample,
            decode_slot_tokens,
            decode_samples,
        )
    }

    pub fn prefill_ragged_batch_gpu_ex(
        &mut self,
        chunks: &[(usize, &[u32], Option<GpuSampleReq>)],
        skip_mtp_prefill: bool,
    ) -> Result<Vec<Option<u32>>> {
        self.last_stream_ladder = None;
        if let Some(ref mut m) = self.mirror {
            if let Some(ref e) = self.mirror_failed {
                bail!("TP mirror channel failed: {e}");
            }
            let r = m.send_pipelined_with(
                OP_PREFILL_RAGGED_BATCH_GPU_EX,
                false,
                |buf, seq, flags| encode_prefill_ragged(buf, seq, flags, chunks, skip_mtp_prefill),
                || {
                    self.engine
                        .prefill_ragged_batch_gpu_ex(chunks, skip_mtp_prefill)
                },
            );
            return self.sync_mirror_err(r);
        }
        self.engine
            .prefill_ragged_batch_gpu_ex(chunks, skip_mtp_prefill)
    }

    pub fn prefill_ragged_batch_with_images(
        &mut self,
        chunks: &[(usize, &[u32], Option<GpuSampleReq>, Option<&ChunkImageEmbeds>)],
        skip_mtp_prefill: bool,
    ) -> Result<Vec<Option<u32>>> {
        let any_img = chunks
            .iter()
            .any(|&(_, _, _, im)| im.is_some_and(|c| !c.is_empty()));
        if !any_img {
            let base: Vec<(usize, &[u32], Option<GpuSampleReq>)> =
                chunks.iter().map(|&(s, t, sr, _)| (s, t, sr)).collect();
            return self.prefill_ragged_batch_gpu_ex(&base, skip_mtp_prefill);
        }
        self.last_stream_ladder = None;
        if let Some(ref mut m) = self.mirror {
            if let Some(ref e) = self.mirror_failed {
                bail!("TP mirror channel failed: {e}");
            }
            let r = m.send_pipelined_with(
                OP_PREFILL_RAGGED_WITH_IMAGES,
                false,
                |buf, seq, flags| {
                    encode_prefill_ragged_with_images(buf, seq, flags, chunks, skip_mtp_prefill)
                },
                || {
                    self.engine
                        .prefill_ragged_batch_with_images(chunks, skip_mtp_prefill)
                },
            );
            return self.sync_mirror_err(r);
        }
        self.engine
            .prefill_ragged_batch_with_images(chunks, skip_mtp_prefill)
    }

    pub fn decode_batch_gpu(
        &mut self,
        slot_tokens: &[(usize, u32)],
        samples: Option<&[GpuSampleReq]>,
        use_decode_stream: bool,
    ) -> Result<Vec<u32>> {
        if let Some(ref mut m) = self.mirror {
            if let Some(ref e) = self.mirror_failed {
                bail!("TP mirror channel failed: {e}");
            }
            let r = m.send_pipelined_with(
                OP_DECODE_BATCH_GPU,
                false,
                |buf, seq, flags| {
                    encode_decode_batch_gpu(buf, seq, flags, slot_tokens, samples, use_decode_stream)
                },
                || {
                    self.engine
                        .decode_batch_gpu(slot_tokens, samples, use_decode_stream)
                },
            );
            return self.sync_mirror_err(r);
        }
        self.engine
            .decode_batch_gpu(slot_tokens, samples, use_decode_stream)
    }

    pub fn decode_batch_greedy(
        &mut self,
        slot_tokens: &[(usize, u32)],
        use_decode_stream: bool,
    ) -> Result<Vec<u32>> {
        if let Some(ref mut m) = self.mirror {
            if let Some(ref e) = self.mirror_failed {
                bail!("TP mirror channel failed: {e}");
            }
            let r = m.send_pipelined_with(
                OP_DECODE_BATCH_GREEDY,
                false,
                |buf, seq, flags| {
                    encode_decode_batch_greedy(buf, seq, flags, slot_tokens, use_decode_stream)
                },
                || {
                    self.engine
                        .decode_batch_greedy(slot_tokens, use_decode_stream)
                },
            );
            return self.sync_mirror_err(r);
        }
        self.engine
            .decode_batch_greedy(slot_tokens, use_decode_stream)
    }

    pub fn decode_speculative_mtp_c1_gpu(
        &mut self,
        slot: usize,
        cur_token: u32,
        sample: Option<GpuSampleReq>,
    ) -> Result<SpecDecodeOutcome> {
        let leader_depth = self.mirror.is_some().then(|| self.engine.choose_mtp_depth(slot));
        if mtp_depth_trace_enabled() {
            tracing::info!(
                rank = 0,
                slot,
                chosen_depth = leader_depth,
                "TP_TRACE mtp_c1_choose"
            );
        }
        if let Some(ref mut m) = self.mirror {
            if let Some(ref e) = self.mirror_failed {
                bail!("TP mirror channel failed: {e}");
            }
            let r = m.send_pipelined_with(
                OP_DECODE_SPECULATIVE_MTP_C1_GPU,
                false,
                |buf, seq, flags| {
                    encode_mtp_c1(buf, seq, flags, slot, cur_token, sample, leader_depth)
                },
                || {
                    self.engine
                        .decode_speculative_mtp_c1_gpu(slot, cur_token, sample)
                },
            );
            return self.sync_mirror_err(r);
        }
        self.engine
            .decode_speculative_mtp_c1_gpu(slot, cur_token, sample)
    }

    pub fn prefill_full(&mut self, slot: usize, tokens: &[u32]) -> Result<Vec<f32>> {
        self.last_stream_ladder = None;
        if let Some(ref mut m) = self.mirror {
            if let Some(ref e) = self.mirror_failed {
                bail!("TP mirror channel failed: {e}");
            }
            let r = m.send_pipelined_with(
                OP_PREFILL_FULL,
                false,
                |buf, seq, flags| encode_slot_tokens(buf, OP_PREFILL_FULL, seq, flags, slot, tokens),
                || self.engine.prefill_full(slot, tokens),
            );
            return self.sync_mirror_err(r);
        }
        self.engine.prefill_full(slot, tokens)
    }

    pub fn check_bnb_lm_head_parity(&mut self) -> Result<(u32, u32, u32, u32, f64)> {
        if let Some(ref mut m) = self.mirror {
            if let Some(ref e) = self.mirror_failed {
                bail!("TP mirror channel failed: {e}");
            }
            let r = m.send_pipelined_with(
                OP_CHECK_BNB_LM_HEAD_PARITY,
                true,
                |buf, seq, flags| encode_empty(buf, OP_CHECK_BNB_LM_HEAD_PARITY, seq, flags),
                || self.engine.check_bnb_lm_head_parity(),
            );
            return self.sync_mirror_err(r);
        }
        self.engine.check_bnb_lm_head_parity()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_frame<W: Write, T: Serialize>(w: &mut W, msg: &T) -> Result<()> {
        let buf = serde_json::to_vec(msg).context("serialize mirror frame")?;
        let len = u32::try_from(buf.len()).context("mirror frame too large")?;
        w.write_all(&len.to_be_bytes())?;
        w.write_all(&buf)?;
        w.flush()?;
        Ok(())
    }

    fn read_frame<R: Read, T: for<'de> Deserialize<'de>>(r: &mut R) -> Result<Option<T>> {
        let mut len_buf = [0u8; 4];
        match r.read_exact(&mut len_buf) {
            Ok(()) => {}
            Err(e)
                if matches!(
                    e.kind(),
                    ErrorKind::UnexpectedEof | ErrorKind::ConnectionReset | ErrorKind::BrokenPipe
                ) =>
            {
                return Ok(None);
            }
            Err(e) => return Err(e.into()),
        }
        let len = u32::from_be_bytes(len_buf) as usize;
        if len > MAX_MIRROR_FRAME_BYTES {
            bail!("mirror frame length {len} exceeds limit");
        }
        let mut buf = vec![0u8; len];
        match r.read_exact(&mut buf) {
            Ok(()) => {}
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => return Ok(None),
            Err(e) => return Err(e.into()),
        }
        let msg = serde_json::from_slice(&buf).context("deserialize mirror frame")?;
        Ok(Some(msg))
    }

    #[test]
    fn ladder_labels_and_wire_ids_roundtrip_all_variants() {
        for l in [
            Gb10GreenCtxLadder::FullGpu,
            Gb10GreenCtxLadder::RaggedInline,
            Gb10GreenCtxLadder::LightMixed,
            Gb10GreenCtxLadder::HeavyMixed,
            Gb10GreenCtxLadder::LongCtxFallback,
        ] {
            let label = ladder_to_label(l);
            assert_eq!(ladder_from_label(&label).unwrap(), l);
            assert_eq!(ladder_from_u8(ladder_to_u8(l)).unwrap(), l);
        }
        assert!(ladder_from_label("bogus").is_err());
        assert!(ladder_from_u8(255).is_err());
    }

    #[test]
    fn mirror_mtp_depth_command_roundtrips_and_overrides_follower_opts() {
        let cmd = MirrorCmd::DecodeSpeculativeMtpC1Gpu {
            slot: 4,
            cur_token: 123,
            sample: None,
            leader_depth: Some(2),
        };
        let mut buf = Vec::new();
        write_frame(&mut buf, &cmd).unwrap();
        let mut cur = std::io::Cursor::new(buf);
        let decoded: MirrorCmd = read_frame(&mut cur).unwrap().unwrap();
        match decoded {
            MirrorCmd::DecodeSpeculativeMtpC1Gpu {
                slot,
                cur_token,
                leader_depth,
                ..
            } => {
                assert_eq!(slot, 4);
                assert_eq!(cur_token, 123);
                assert_eq!(leader_depth, Some(2));
            }
            other => panic!("unexpected decoded command: {other:?}"),
        }

        let legacy = serde_json::to_vec(&serde_json::json!({
            "DecodeSpeculativeMtpC1Gpu": {"slot": 1, "cur_token": 7, "sample": null}
        }))
        .unwrap();
        let parsed: MirrorCmd = serde_json::from_slice(&legacy).unwrap();
        match parsed {
            MirrorCmd::DecodeSpeculativeMtpC1Gpu { leader_depth, .. } => {
                assert_eq!(leader_depth, None);
            }
            other => panic!("unexpected legacy command: {other:?}"),
        }

        let mut opts = EngineOptions {
            mtp_adaptive: true,
            mtp_depth: 5,
            ..EngineOptions::default()
        };
        let prev = apply_leader_mtp_depth(&mut opts, Some(2)).unwrap();
        assert!(!opts.mtp_adaptive);
        assert_eq!(opts.mtp_depth, 2);
        restore_mtp_depth(&mut opts, Some(prev));
        assert!(opts.mtp_adaptive);
        assert_eq!(opts.mtp_depth, 5);
        assert!(apply_leader_mtp_depth(&mut opts, None).is_none());
    }

    #[test]
    fn binary_protocol_roundtrips_compact_frames_and_bounds_wire_size() {
        let mut buf = Vec::new();
        encode_decode_batch_greedy(&mut buf, 7, 0, &[(0, 4242)], false).unwrap();
        assert!(
            buf.len() <= 32,
            "C=1 greedy binary frame too large: {} bytes",
            buf.len()
        );
        assert_eq!(&buf[0..2], b"P1");

        encode_mtp_c1(&mut buf, 8, 0, 3, 999, None, Some(3)).unwrap();
        assert!(
            buf.len() <= 32,
            "MTP greedy binary frame too large: {} bytes",
            buf.len()
        );
        let sample = GpuSampleReq {
            temperature: 1.0,
            top_p: 1.0,
            min_p: 0.005,
            seed: 42,
        };
        encode_mtp_c1(&mut buf, 9, 0, 3, 999, Some(sample), Some(2)).unwrap();
        assert!(
            buf.len() <= 48,
            "MTP sampled binary frame too large: {} bytes",
            buf.len()
        );

        let pairs64: Vec<(usize, u32)> = (0..64).map(|i| (i, 1000 + i as u32)).collect();
        encode_decode_batch_gpu(&mut buf, 10, 0, &pairs64, None, false).unwrap();
        assert!(
            buf.len() <= 416,
            "C=64 greedy binary frame too large: {} bytes",
            buf.len()
        );

        let mut dec = FollowerDecoder::new();
        let mut cur = std::io::Cursor::new(&buf);
        let hdr = dec.read_cmd(&mut cur).unwrap().unwrap();
        assert_eq!(hdr.seq, 10);
        assert_eq!(hdr.opcode, OP_DECODE_BATCH_GPU);
        assert_eq!(hdr.flags, 0);
        let (use_dec, has_samples) = dec.decode_batch_gpu().unwrap();
        assert!(!use_dec);
        assert!(!has_samples);
        assert_eq!(dec.pairs, pairs64);
    }

    #[test]
    fn binary_protocol_roundtrips_all_cmd_variants_and_reuses_buffers() {
        let mut dec = FollowerDecoder::new();
        let mut send_buf = Vec::with_capacity(4096);
        let sample = GpuSampleReq {
            temperature: 1.0,
            top_p: 1.0,
            min_p: 0.005,
            seed: 0xdead_beef,
        };
        let chunks: [(usize, &[u32], Option<GpuSampleReq>); 2] =
            [(1, &[10, 11, 12], None), (4, &[20, 21], Some(sample))];
        encode_prefill_ragged(&mut send_buf, 11, 0, &chunks, true).unwrap();
        let mut cur = std::io::Cursor::new(&send_buf);
        let hdr = dec.read_cmd(&mut cur).unwrap().unwrap();
        assert_eq!(hdr.opcode, OP_PREFILL_RAGGED_BATCH_GPU_EX);
        let skip_mtp = dec.decode_prefill_ragged().unwrap();
        assert!(skip_mtp);
        assert_eq!(dec.chunk_meta.len(), 2);
        assert_eq!(
            &dec.flat_tokens[dec.chunk_meta[0].1..dec.chunk_meta[0].2],
            &[10, 11, 12]
        );
        assert_eq!(
            &dec.flat_tokens[dec.chunk_meta[1].1..dec.chunk_meta[1].2],
            &[20, 21]
        );
        assert_eq!(dec.chunk_meta[1].3.unwrap().seed, 0xdead_beef);

        let ptr_before = send_buf.as_ptr();
        let cap_before = send_buf.capacity();
        encode_select_streams(&mut send_buf, 12, 0, Gb10GreenCtxLadder::FullGpu).unwrap();
        assert_eq!(send_buf.len(), CMD_HEADER_LEN + 1);
        assert_eq!(send_buf.as_ptr(), ptr_before);
        assert_eq!(send_buf.capacity(), cap_before);

        encode_set_opts(
            &mut send_buf,
            13,
            FLAG_ACK_REQUIRED,
            SetOptsWire {
                mtp_enabled: true,
                mtp_adaptive: false,
                mtp_depth: 3,
                draft_shortlist_vocab: 65_536,
                mtp_use_fp8_lm_head: false,
                max_prefill_chunk: Some(2048),
            },
        )
        .unwrap();
        let mut cur = std::io::Cursor::new(&send_buf);
        let hdr = dec.read_cmd(&mut cur).unwrap().unwrap();
        assert_eq!(hdr.opcode, OP_SET_OPTS);
        assert_eq!(hdr.flags, FLAG_ACK_REQUIRED);
        let opts = dec.decode_set_opts().unwrap();
        assert!(opts.mtp_enabled);
        assert!(!opts.mtp_adaptive);
        assert_eq!(opts.mtp_depth, 3);
        assert_eq!(opts.draft_shortlist_vocab, 65_536);
        assert!(!opts.mtp_use_fp8_lm_head);
        assert_eq!(opts.max_prefill_chunk, Some(2048));

        encode_step_mixed_prefill_and_decode(
            &mut send_buf,
            14,
            0,
            MixedStepWire {
                ladder: Gb10GreenCtxLadder::LightMixed,
                prefill_slot: 3,
                prefill_tokens: &[1, 2, 3],
                prefill_final_sample: Some(sample),
                pairs: &[(0, 9), (1, 10)],
                samples: &[sample],
            },
        )
        .unwrap();
        let mut cur = std::io::Cursor::new(&send_buf);
        let hdr = dec.read_cmd(&mut cur).unwrap().unwrap();
        assert_eq!(hdr.opcode, OP_STEP_MIXED_PREFILL_AND_DECODE_GPU);
        let (ladder, p_slot, p_sample) = dec.decode_step_mixed_prefill_and_decode().unwrap();
        assert_eq!(ladder, Gb10GreenCtxLadder::LightMixed);
        assert_eq!(p_slot, 3);
        assert_eq!(dec.tokens, vec![1, 2, 3]);
        assert_eq!(p_sample.unwrap().seed, 0xdead_beef);
        assert_eq!(dec.pairs, vec![(0, 9), (1, 10)]);
        assert_eq!(dec.samples.len(), 1);
    }

    #[test]
    fn mirror_pipelined_send_slot_busy_restore_mismatch_and_async_error() {
        use std::net::TcpListener;
        use std::thread;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            sock.set_nodelay(true).unwrap();
            let mut dec = FollowerDecoder::new();
            let mut rbuf = Vec::with_capacity(256);

            let h1 = dec.read_cmd(&mut sock).unwrap().unwrap();
            assert_eq!(h1.opcode, OP_DECODE_BATCH_GREEDY);
            assert_eq!(h1.flags & FLAG_ACK_REQUIRED, 0);

            let h2 = dec.read_cmd(&mut sock).unwrap().unwrap();
            assert_eq!(h2.opcode, OP_ALLOC_SLOT);
            assert_ne!(h2.flags & FLAG_ACK_REQUIRED, 0);
            write_reply(&mut sock, &mut rbuf, h2.seq, REPLY_SLOT_BUSY, 0, "").unwrap();

            let h3 = dec.read_cmd(&mut sock).unwrap().unwrap();
            assert_eq!(h3.opcode, OP_ALLOC_SLOT);
            write_reply(&mut sock, &mut rbuf, h3.seq, REPLY_OK, 5, "").unwrap();

            let h4 = dec.read_cmd(&mut sock).unwrap().unwrap();
            assert_eq!(h4.opcode, OP_RESTORE_CACHED_PREFIX);
            write_reply(&mut sock, &mut rbuf, h4.seq, REPLY_OK, 128, "").unwrap();

            let h5 = dec.read_cmd(&mut sock).unwrap().unwrap();
            assert_eq!(h5.opcode, OP_DECODE_BATCH_GREEDY);
            write_reply(&mut sock, &mut rbuf, h5.seq, REPLY_ERR, 0, "boom").unwrap();
        });

        let mut mirror = TpMirror::connect("127.0.0.1", addr.port()).unwrap();
        mirror.sync_all = false;

        let t0 = Instant::now();
        mirror.send_decode_batch_greedy(&[(0, 7)], false).unwrap();
        assert!(t0.elapsed() < Duration::from_millis(50));

        let busy_res =
            mirror.alloc_slot_with(|| Err(anyhow::anyhow!("all concurrent slots busy")));
        assert!(busy_res.is_err());
        assert!(!mirror.is_failed(), "slot busy must not poison mirror");

        assert_eq!(mirror.alloc_slot_with(|| Ok(5)).unwrap(), 5);

        let mismatch = mirror.restore_cached_prefix_with(5, &[1, 2, 3], || Ok(256));
        assert!(mismatch.is_err());
        assert!(mismatch.unwrap_err().to_string().contains("desync"));

        mirror.mirror_failed = None;
        mirror.send_decode_batch_greedy(&[(5, 9)], false).unwrap();
        thread::sleep(Duration::from_millis(20));
        let async_err = mirror.drain_async_errors();
        assert!(async_err.is_err());
        assert!(async_err.unwrap_err().to_string().contains("boom"));
        srv.join().unwrap();
    }

    #[test]
    fn select_streams_dedup_resets_after_prefill() {
        assert!(should_send_select_streams(None, Gb10GreenCtxLadder::FullGpu, 2));
        assert!(!should_send_select_streams(
            Some(Gb10GreenCtxLadder::FullGpu),
            Gb10GreenCtxLadder::FullGpu,
            2
        ));
        assert!(!should_send_select_streams(
            Some(Gb10GreenCtxLadder::FullGpu),
            Gb10GreenCtxLadder::HeavyMixed,
            2
        ));
        assert!(should_send_select_streams(
            Some(Gb10GreenCtxLadder::FullGpu),
            Gb10GreenCtxLadder::HeavyMixed,
            1
        ));
    }

    #[test]
    fn alloc_and_restore_wire_truncation_packing_and_coalescing() {
        use std::net::TcpListener;
        use std::thread;

        let toks = vec![10u32, 20, 30, 40, 50];
        assert_eq!(truncate_prefix_match_tokens(&toks, 4), &toks[..5]);
        assert_eq!(truncate_prefix_match_tokens(&toks, 3), &toks[..4]);
        assert_eq!(truncate_prefix_match_tokens(&toks, 100), toks.as_slice());

        let packed = pack_alloc_and_restore_reply(17, 65_536).unwrap();
        assert_eq!(unpack_alloc_and_restore_reply(packed), (17, 65_536));

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            sock.set_nodelay(true).unwrap();
            let mut dec = FollowerDecoder::new();
            let mut rbuf = Vec::with_capacity(256);

            // Coalesced FreeSlot(1), FreeSlot(2), SelectStreams(FullGpu), Checkpoint (fire-and-forget).
            let h1 = dec.read_cmd(&mut sock).unwrap().unwrap();
            assert_eq!(h1.opcode, OP_FREE_SLOT);
            assert_eq!(h1.flags & FLAG_ACK_REQUIRED, 0);
            assert_eq!(dec.decode_slot().unwrap(), 1);

            let h2 = dec.read_cmd(&mut sock).unwrap().unwrap();
            assert_eq!(h2.opcode, OP_FREE_SLOT);
            assert_eq!(h2.flags & FLAG_ACK_REQUIRED, 0);
            assert_eq!(dec.decode_slot().unwrap(), 2);

            let h3 = dec.read_cmd(&mut sock).unwrap().unwrap();
            assert_eq!(h3.opcode, OP_SELECT_STREAMS);
            assert_eq!(h3.flags & FLAG_ACK_REQUIRED, 0);

            let h4 = dec.read_cmd(&mut sock).unwrap().unwrap();
            assert_eq!(h4.opcode, OP_CHECKPOINT_SLOT_PREFIX);
            assert_eq!(h4.flags & FLAG_ACK_REQUIRED, 0);
            assert_eq!(dec.decode_slot_tokens().unwrap(), 2);
            assert_eq!(dec.tokens, vec![1, 2, 3]);

            // AllocAndRestore busy (must not poison mirror).
            let h5 = dec.read_cmd(&mut sock).unwrap().unwrap();
            assert_eq!(h5.opcode, OP_ALLOC_AND_RESTORE);
            assert_ne!(h5.flags & FLAG_ACK_REQUIRED, 0);
            write_reply(&mut sock, &mut rbuf, h5.seq, REPLY_SLOT_BUSY, 0, "").unwrap();

            // AllocAndRestore OK matching both slot and restored count.
            let h6 = dec.read_cmd(&mut sock).unwrap().unwrap();
            assert_eq!(h6.opcode, OP_ALLOC_AND_RESTORE);
            let mut cur = CursorReader::new(&dec.payload_buf);
            let mut got = Vec::new();
            cur.read_tokens_into(&mut got).unwrap();
            assert_eq!(got, vec![10, 20, 30, 40]);
            write_reply(
                &mut sock,
                &mut rbuf,
                h6.seq,
                REPLY_OK,
                pack_alloc_and_restore_reply(5, 3).unwrap(),
                "",
            )
            .unwrap();

            // AllocAndRestore desync on restored count poisons mirror.
            let h7 = dec.read_cmd(&mut sock).unwrap().unwrap();
            assert_eq!(h7.opcode, OP_ALLOC_AND_RESTORE);
            write_reply(
                &mut sock,
                &mut rbuf,
                h7.seq,
                REPLY_OK,
                pack_alloc_and_restore_reply(5, 2).unwrap(),
                "",
            )
            .unwrap();
        });

        let mut mirror = TpMirror::connect("127.0.0.1", addr.port()).unwrap();
        mirror.sync_all = false;

        mirror.queue_free_slot(1).unwrap();
        mirror.queue_free_slot(2).unwrap();
        mirror.queue_select_streams(Gb10GreenCtxLadder::FullGpu).unwrap();
        assert!(!mirror.pending_buf.is_empty(), "expected queued fire-and-forget frames");

        mirror
            .send_pipelined_with(
                OP_CHECKPOINT_SLOT_PREFIX,
                false,
                |buf, seq, flags| {
                    encode_slot_tokens(buf, OP_CHECKPOINT_SLOT_PREFIX, seq, flags, 2, &[1, 2, 3])
                },
                || Ok(()),
            )
            .unwrap();
        assert!(mirror.pending_buf.is_empty(), "pending frames must flush with next send");

        let mut dummy = ();
        let busy = mirror.alloc_and_restore_with(
            &mut dummy,
            &[10, 20, 30, 40],
            |_| Err(anyhow::anyhow!("all concurrent slots busy")),
            |_, _| {},
        );
        assert!(busy.is_err());
        assert!(!mirror.is_failed());

        let ok = mirror
            .alloc_and_restore_with(&mut dummy, &[10, 20, 30, 40], |_| Ok((5, 3)), |_, _| {})
            .unwrap();
        assert_eq!(ok, (5, 3));

        let mismatch =
            mirror.alloc_and_restore_with(&mut dummy, &[10, 20, 30, 40], |_| Ok((5, 3)), |_, _| {});
        assert!(mismatch.is_err());
        assert!(mismatch.unwrap_err().to_string().contains("desync"));
        srv.join().unwrap();
    }

    #[test]
    fn binary_prefill_ragged_with_images_roundtrips_mixed_chunks() {
        let mut img_rows = vec![0u16; 2 * HIDDEN_SIZE];
        img_rows[0] = 0x3C00;
        img_rows[HIDDEN_SIZE + 17] = 0x4200;
        let img = ChunkImageEmbeds {
            positions: vec![1, 2],
            rows_bf16: img_rows,
        };
        let chunks: [(usize, &[u32], Option<GpuSampleReq>, Option<&ChunkImageEmbeds>); 2] = [
            (0, &[1, 10, 10, 13], None, Some(&img)),
            (
                3,
                &[5, 6],
                Some(GpuSampleReq {
                    temperature: 1.0,
                    top_p: 1.0,
                    min_p: 0.005,
                    seed: 7,
                }),
                None,
            ),
        ];
        let mut wire = Vec::new();
        encode_prefill_ragged_with_images(&mut wire, 42, FLAG_ACK_REQUIRED, &chunks, true).unwrap();
        let mut cur = std::io::Cursor::new(wire);
        let mut dec = FollowerDecoder::new();
        let hdr = dec.read_cmd(&mut cur).unwrap().unwrap();
        assert_eq!(hdr.opcode, OP_PREFILL_RAGGED_WITH_IMAGES);
        assert_eq!(hdr.seq, 42);
        let skip_mtp = dec.decode_prefill_ragged_with_images().unwrap();
        assert!(skip_mtp);
        assert_eq!(dec.chunk_meta.len(), 2);
        assert_eq!(&dec.flat_tokens[dec.chunk_meta[0].1..dec.chunk_meta[0].2], &[1, 10, 10, 13]);
        assert_eq!(&dec.flat_tokens[dec.chunk_meta[1].1..dec.chunk_meta[1].2], &[5, 6]);
        let got_img = dec.chunk_images[0].as_ref().unwrap();
        assert_eq!(got_img.positions, vec![1, 2]);
        assert_eq!(got_img.rows_bf16[0], 0x3C00);
        assert_eq!(got_img.rows_bf16[HIDDEN_SIZE + 17], 0x4200);
        assert!(dec.chunk_images[1].is_none());
    }
}
