//! Tool-aware frozen system-prompt GPU state snapshots (`.q4state`) and host-RAM / VRAM residency bank.

use qwen4_core::KvCacheDType;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use thiserror::Error;
use zeroize::{Zeroize, Zeroizing};

/// Binary magic header for `.q4state` frozen tool state files.
pub const STATE_SNAPSHOT_MAGIC: [u8; 8] = *b"Q4STAT01";
/// Binary format version for `.q4state`.
pub const STATE_SNAPSHOT_VERSION: u32 = 1;
/// Fixed header boundary in bytes (4 KiB, naturally 256-byte aligned for the payload).
pub const HEADER_BOUNDARY_BYTES: usize = 4096;
/// Required byte alignment for every binary tensor section inside the payload.
pub const PAYLOAD_SECTION_ALIGN: usize = 256;
/// Default host-RAM cache budget for `ToolStateBank` (512 MiB).
pub const DEFAULT_MAX_HOST_BYTES: usize = 512 * 1024 * 1024;

const HEADER_PREFIX_BYTES: usize = 16; // 8 magic + 4 version + 4 json_len
const FNV1A64_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A64_PRIME: u64 = 0x0000_0100_0000_01b3;

static ATOMIC_TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Error)]
pub enum StateSnapshotError {
    #[error("snapshot I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid snapshot input: {0}")]
    InvalidInput(String),
    #[error("serialized header ({actual} bytes) exceeds 4 KiB header boundary ({limit} bytes)")]
    HeaderTooLarge { actual: usize, limit: usize },
    #[error("corrupted state snapshot at {path}: {reason}")]
    CorruptedSnapshot { path: PathBuf, reason: String },
    #[error(
        "state snapshot checksum mismatch at {path}: stored={stored:#018x}, computed={computed:#018x}"
    )]
    ChecksumMismatch {
        path: PathBuf,
        stored: u64,
        computed: u64,
    },
    #[error(
        "state snapshot built for weights/kernels fingerprint {stored:#018x}, engine expects {expected:#018x}"
    )]
    FingerprintMismatch { stored: u64, expected: u64 },
}

/// Byte offset (256-byte aligned, relative to payload start at file offset 4096) and byte length of a binary section.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SectionSpan {
    pub offset: usize,
    pub len: usize,
}

/// JSON-serialized metadata header stored in the first 4 KiB of a `.q4state` file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateSnapshotHeader {
    pub version: u32,
    pub tool_id: String,
    pub release: String,
    pub prompt_hash_fnv1a64: u64,
    pub prompt_token_len: usize,
    pub next_rope_pos: i32,
    pub kv_dtype: KvCacheDType,
    pub num_full_layers: usize,
    pub has_mtp_kv: bool,
    pub num_linear_layers: usize,
    pub has_ple_conv: bool,
    pub full_k_bytes: SectionSpan,
    pub full_v_bytes: SectionSpan,
    pub mtp_k_bytes: SectionSpan,
    pub mtp_v_bytes: SectionSpan,
    #[serde(default)]
    pub mtp_last_hc_bytes: SectionSpan,
    pub ssm_bytes: SectionSpan,
    pub conv_bytes: SectionSpan,
    pub ple_conv_bytes: SectionSpan,
    pub prompt_tokens_bytes: SectionSpan,
    pub payload_checksum_fnv1a64: u64,
    /// Optional hardware-accelerated parallel CRC32C checksum over the payload bytes. When
    /// present, [`FrozenToolState::load_from_file`] verifies it across the P-core pool instead of
    /// running serial single-core FNV-1a; `None` falls back to `payload_checksum_fnv1a64`.
    #[serde(default)]
    pub payload_checksum_crc32c: Option<u32>,
    /// Fingerprint of the weights + kernels that produced this state. `0` means unfingerprinted
    /// (legacy files written before this field existed), and is omitted from the JSON header.
    #[serde(default)]
    pub weights_fingerprint: u64,
    /// Optional compact BF16 QSA indexer pooled K cache (`[num_full_layers, blocks, 128]` BF16,
    /// 640 B/tok) so restoring a snapshot preserves sparse attention without dense O(N^2) fallback.
    #[serde(default)]
    pub qsa_pooled_k_bytes: SectionSpan,
    /// Valid token prefix length covered by `qsa_pooled_k_bytes` (0 when absent).
    #[serde(default)]
    pub qsa_valid_len: usize,
}

impl StateSnapshotHeader {
    /// Rejects a snapshot produced by different weights or kernels. A stored or expected
    /// fingerprint of `0` means "not fingerprinted" and is accepted, so legacy files keep loading.
    pub fn validate_fingerprint(&self, expected: u64) -> Result<(), StateSnapshotError> {
        if self.weights_fingerprint == 0 || expected == 0 || self.weights_fingerprint == expected {
            return Ok(());
        }
        Err(StateSnapshotError::FingerprintMismatch {
            stored: self.weights_fingerprint,
            expected,
        })
    }

    /// Strict fingerprint check for live serving: when `expected != 0`, rejects unfingerprinted
    /// (`0`) snapshots as well as mismatched fingerprints so stale `.q4state` files cannot load.
    pub fn validate_fingerprint_strict(&self, expected: u64) -> Result<(), StateSnapshotError> {
        if expected == 0 || self.weights_fingerprint == expected {
            return Ok(());
        }
        Err(StateSnapshotError::FingerprintMismatch {
            stored: self.weights_fingerprint,
            expected,
        })
    }

    /// Serializes the header into standards-compliant JSON compatible with `serde_json`.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(640);
        out.push('{');
        push_kv_u64(&mut out, "version", u64::from(self.version), true);
        push_kv_str(&mut out, "tool_id", &self.tool_id, false);
        push_kv_str(&mut out, "release", &self.release, false);
        push_kv_u64(
            &mut out,
            "prompt_hash_fnv1a64",
            self.prompt_hash_fnv1a64,
            false,
        );
        push_kv_u64(
            &mut out,
            "prompt_token_len",
            self.prompt_token_len as u64,
            false,
        );
        push_kv_i64(
            &mut out,
            "next_rope_pos",
            i64::from(self.next_rope_pos),
            false,
        );
        let dtype_str = match self.kv_dtype {
            KvCacheDType::BF16 => "BF16",
            KvCacheDType::FP8E4M3 => "FP8E4M3",
        };
        push_kv_str(&mut out, "kv_dtype", dtype_str, false);
        push_kv_u64(
            &mut out,
            "num_full_layers",
            self.num_full_layers as u64,
            false,
        );
        push_kv_bool(&mut out, "has_mtp_kv", self.has_mtp_kv, false);
        push_kv_u64(
            &mut out,
            "num_linear_layers",
            self.num_linear_layers as u64,
            false,
        );
        push_kv_bool(&mut out, "has_ple_conv", self.has_ple_conv, false);
        push_kv_span(&mut out, "full_k_bytes", self.full_k_bytes);
        push_kv_span(&mut out, "full_v_bytes", self.full_v_bytes);
        push_kv_span(&mut out, "mtp_k_bytes", self.mtp_k_bytes);
        push_kv_span(&mut out, "mtp_v_bytes", self.mtp_v_bytes);
        if self.mtp_last_hc_bytes.len > 0 {
            push_kv_span(&mut out, "mtp_last_hc_bytes", self.mtp_last_hc_bytes);
        }
        push_kv_span(&mut out, "ssm_bytes", self.ssm_bytes);
        push_kv_span(&mut out, "conv_bytes", self.conv_bytes);
        push_kv_span(&mut out, "ple_conv_bytes", self.ple_conv_bytes);
        push_kv_span(&mut out, "prompt_tokens_bytes", self.prompt_tokens_bytes);
        push_kv_u64(
            &mut out,
            "payload_checksum_fnv1a64",
            self.payload_checksum_fnv1a64,
            false,
        );
        if let Some(crc) = self.payload_checksum_crc32c {
            push_kv_u64(&mut out, "payload_checksum_crc32c", u64::from(crc), false);
        }
        if self.weights_fingerprint != 0 {
            push_kv_u64(
                &mut out,
                "weights_fingerprint",
                self.weights_fingerprint,
                false,
            );
        }
        if self.qsa_pooled_k_bytes.len > 0 {
            push_kv_span(&mut out, "qsa_pooled_k_bytes", self.qsa_pooled_k_bytes);
        }
        if self.qsa_valid_len > 0 {
            push_kv_u64(&mut out, "qsa_valid_len", self.qsa_valid_len as u64, false);
        }
        out.push('}');
        out
    }

    /// Parses a JSON-encoded [`StateSnapshotHeader`].
    pub fn from_json(json: &str) -> Result<Self, String> {
        let mut parser = JsonParser::new(json);
        let header = parser.parse_header()?;
        parser.skip_ws();
        if !parser.is_eof() {
            return Err(format!("trailing characters at byte {}", parser.pos));
        }
        Ok(header)
    }

    fn all_spans(&self) -> [(&'static str, SectionSpan); 10] {
        [
            ("full_k_bytes", self.full_k_bytes),
            ("full_v_bytes", self.full_v_bytes),
            ("mtp_k_bytes", self.mtp_k_bytes),
            ("mtp_v_bytes", self.mtp_v_bytes),
            ("mtp_last_hc_bytes", self.mtp_last_hc_bytes),
            ("ssm_bytes", self.ssm_bytes),
            ("conv_bytes", self.conv_bytes),
            ("ple_conv_bytes", self.ple_conv_bytes),
            ("prompt_tokens_bytes", self.prompt_tokens_bytes),
            ("qsa_pooled_k_bytes", self.qsa_pooled_k_bytes),
        ]
    }
}

/// Exact FNV-1a 64-bit hash over a byte slice.
pub fn fnv1a64_bytes(bytes: &[u8]) -> u64 {
    let mut hash = FNV1A64_OFFSET_BASIS;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV1A64_PRIME);
    }
    hash
}

/// Reflected Castagnoli CRC32C polynomial (`0x82F6_3B78`).
const CRC32C_POLY: u32 = 0x82F6_3B78;

/// Software Castagnoli CRC32C over `bytes` starting from an uninverted `init_crc` (pass `0` for
/// a fresh checksum).
pub fn crc32c_sw(init_crc: u32, bytes: &[u8]) -> u32 {
    let mut crc = !init_crc;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (CRC32C_POLY & mask);
        }
    }
    !crc
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
unsafe fn crc32c_aarch64_hw(init_crc: u32, bytes: &[u8]) -> u32 {
    use std::arch::aarch64::{__crc32cb, __crc32cd, __crc32ch, __crc32cw};
    let mut crc = !init_crc;
    let mut chunks = bytes.chunks_exact(8);
    for c in &mut chunks {
        let v = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        crc = __crc32cd(crc, v);
    }
    let mut rem = chunks.remainder();
    if rem.len() >= 4 {
        let v = u32::from_le_bytes([rem[0], rem[1], rem[2], rem[3]]);
        crc = __crc32cw(crc, v);
        rem = &rem[4..];
    }
    if rem.len() >= 2 {
        let v = u16::from_le_bytes([rem[0], rem[1]]);
        crc = __crc32ch(crc, v);
        rem = &rem[2..];
    }
    if let Some(&b) = rem.first() {
        crc = __crc32cb(crc, b);
    }
    !crc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn crc32c_x86_hw(init_crc: u32, bytes: &[u8]) -> u32 {
    use std::arch::x86_64::{_mm_crc32_u8, _mm_crc32_u32, _mm_crc32_u64};
    let mut crc = u64::from(!init_crc);
    let mut chunks = bytes.chunks_exact(8);
    for c in &mut chunks {
        let v = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        crc = _mm_crc32_u64(crc, v);
    }
    let mut crc32 = crc as u32;
    let mut rem = chunks.remainder();
    if rem.len() >= 4 {
        let v = u32::from_le_bytes([rem[0], rem[1], rem[2], rem[3]]);
        crc32 = _mm_crc32_u32(crc32, v);
        rem = &rem[4..];
    }
    for &b in rem {
        crc32 = _mm_crc32_u8(crc32, b);
    }
    !crc32
}

/// Hardware-accelerated Castagnoli CRC32C (`__crc32cd` on ARMv8/Grace, `_mm_crc32_u64` on
/// x86_64 SSE4.2, exact software fallback elsewhere).
pub fn crc32c_hw(init_crc: u32, bytes: &[u8]) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("crc") {
            // SAFETY: Runtime feature check confirmed ARMv8 CRC32 instructions are available.
            return unsafe { crc32c_aarch64_hw(init_crc, bytes) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("sse4.2") {
            // SAFETY: Runtime feature check confirmed SSE4.2 CRC32 instructions are available.
            return unsafe { crc32c_x86_hw(init_crc, bytes) };
        }
    }
    crc32c_sw(init_crc, bytes)
}

fn gf2_matrix_times(mat: &[u32; 32], mut vec: u32) -> u32 {
    let mut sum = 0u32;
    let mut idx = 0usize;
    while vec != 0 {
        if (vec & 1) != 0 {
            sum ^= mat[idx];
        }
        vec >>= 1;
        idx += 1;
    }
    sum
}

fn gf2_matrix_square(square: &mut [u32; 32], mat: &[u32; 32]) {
    for n in 0..32 {
        square[n] = gf2_matrix_times(mat, mat[n]);
    }
}

/// Combines two Castagnoli CRC32C checksums `crc1 = crc32c(A)` and `crc2 = crc32c(B)` where
/// `len2 = B.len()`, returning `crc32c(A || B)` in O(log(len2)) GF(2) matrix squarings.
pub fn crc32c_combine(mut crc1: u32, crc2: u32, mut len2: usize) -> u32 {
    if len2 == 0 {
        return crc1;
    }
    let mut odd = [0u32; 32];
    let mut even = [0u32; 32];
    odd[0] = CRC32C_POLY;
    let mut row = 1u32;
    for item in odd.iter_mut().skip(1) {
        *item = row;
        row <<= 1;
    }
    gf2_matrix_square(&mut even, &odd);
    gf2_matrix_square(&mut odd, &even);

    loop {
        gf2_matrix_square(&mut even, &odd);
        if (len2 & 1) != 0 {
            crc1 = gf2_matrix_times(&even, crc1);
        }
        len2 >>= 1;
        if len2 == 0 {
            break;
        }
        gf2_matrix_square(&mut odd, &even);
        if (len2 & 1) != 0 {
            crc1 = gf2_matrix_times(&odd, crc1);
        }
        len2 >>= 1;
        if len2 == 0 {
            break;
        }
    }
    crc1 ^ crc2
}

/// Minimum payload size (1 MiB) before splitting CRC32C across the P-core worker pool.
const PARALLEL_CRC32C_MIN_BYTES: usize = 1024 * 1024;

/// Computes exact hardware-accelerated CRC32C over `bytes`, parallelized across the dedicated
/// P-core pool for payloads `>= 1 MiB` using GF(2) [`crc32c_combine`].
pub fn crc32c_parallel(bytes: &[u8]) -> u32 {
    if bytes.len() < PARALLEL_CRC32C_MIN_BYTES {
        return crc32c_hw(0, bytes);
    }
    let pool = qwen4_core::thread_affinity::p_core_pool();
    let chunks = pool
        .worker_count()
        .clamp(1, 8)
        .min(bytes.len() / (256 * 1024))
        .max(1);
    if chunks <= 1 {
        return crc32c_hw(0, bytes);
    }
    let chunk_size = bytes.len().div_ceil(chunks);
    let slices: Vec<&[u8]> = bytes.chunks(chunk_size).collect();
    let partials: Vec<std::sync::atomic::AtomicU32> = slices
        .iter()
        .map(|_| std::sync::atomic::AtomicU32::new(0))
        .collect();
    pool.parallel_for(slices.len(), |idx| {
        let crc = crc32c_hw(0, slices[idx]);
        partials[idx].store(crc, std::sync::atomic::Ordering::Relaxed);
    });
    let mut combined = partials[0].load(std::sync::atomic::Ordering::Relaxed);
    for idx in 1..slices.len() {
        let next = partials[idx].load(std::sync::atomic::Ordering::Relaxed);
        combined = crc32c_combine(combined, next, slices[idx].len());
    }
    combined
}

/// Exact FNV-1a 64-bit hash over frozen system prompt token IDs (little-endian `i32` bytes).
pub fn fnv1a64_tokens(tokens: &[i32]) -> u64 {
    let mut hash = FNV1A64_OFFSET_BASIS;
    for &tok in tokens {
        for b in tok.to_le_bytes() {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(FNV1A64_PRIME);
        }
    }
    hash
}

/// Borrowed tensor slices used to construct a [`FrozenToolState`].
#[derive(Clone)]
pub struct FrozenToolStateInput<'a> {
    pub tool_id: String,
    pub release: String,
    pub prompt_tokens: &'a [i32],
    pub next_rope_pos: i32,
    pub kv_dtype: KvCacheDType,
    pub num_full_layers: usize,
    pub num_linear_layers: usize,
    pub full_k: &'a [u8],
    pub full_v: &'a [u8],
    pub mtp_k: Option<&'a [u8]>,
    pub mtp_v: Option<&'a [u8]>,
    pub mtp_last_hc: Option<&'a [u8]>,
    pub ssm: &'a [u8],
    pub conv: &'a [u8],
    pub ple_conv: Option<&'a [u8]>,
}

/// In-memory owner of a frozen tool snapshot header and contiguous 256-byte-aligned binary payload.
///
/// A state marked with [`Self::with_zeroize_on_drop`] (a decrypted or assembled blind checkpoint)
/// overwrites its plaintext tensor bytes and prompt tokens before its memory is freed, and so do
/// its clones.
#[derive(Debug, Clone)]
pub struct FrozenToolState {
    header: StateSnapshotHeader,
    payload: Vec<u8>,
    prompt_tokens: Vec<i32>,
    zeroize_on_drop: bool,
}

/// Equality is over the snapshot contents; whether a copy zeroizes on drop is not part of it.
impl PartialEq for FrozenToolState {
    fn eq(&self, other: &Self) -> bool {
        self.header == other.header
            && self.payload == other.payload
            && self.prompt_tokens == other.prompt_tokens
    }
}

impl Eq for FrozenToolState {}

impl Drop for FrozenToolState {
    fn drop(&mut self) {
        if self.zeroize_on_drop {
            self.zeroize_payload();
        }
    }
}

impl FrozenToolState {
    /// Packs tensor sections at 256-byte aligned boundaries and builds a verified [`FrozenToolState`].
    pub fn build(input: FrozenToolStateInput<'_>) -> Result<Self, StateSnapshotError> {
        if input.tool_id.trim().is_empty() {
            return Err(StateSnapshotError::InvalidInput(
                "tool_id must not be empty".into(),
            ));
        }
        if input.release.trim().is_empty() {
            return Err(StateSnapshotError::InvalidInput(
                "release must not be empty".into(),
            ));
        }
        if input.prompt_tokens.is_empty() {
            return Err(StateSnapshotError::InvalidInput(
                "prompt_tokens must not be empty".into(),
            ));
        }

        let mtp_k = input.mtp_k.unwrap_or(&[]);
        let mtp_v = input.mtp_v.unwrap_or(&[]);
        let mtp_last_hc = input.mtp_last_hc.unwrap_or(&[]);
        let has_mtp_kv = !mtp_k.is_empty() || !mtp_v.is_empty();
        if has_mtp_kv && (mtp_k.is_empty() || mtp_v.is_empty()) {
            return Err(StateSnapshotError::InvalidInput(
                "mtp_k and mtp_v must either both be populated or both be empty".into(),
            ));
        }

        let ple_conv = input.ple_conv.unwrap_or(&[]);
        let has_ple_conv = !ple_conv.is_empty();

        let prompt_bytes_len = input
            .prompt_tokens
            .len()
            .checked_mul(4)
            .ok_or_else(|| StateSnapshotError::InvalidInput("prompt_tokens size overflow".into()))?;
        // The serialized prompt is customer text: wipe this temporary copy when it goes.
        let mut prompt_raw = Zeroizing::new(Vec::with_capacity(prompt_bytes_len));
        for &tok in input.prompt_tokens {
            prompt_raw.extend_from_slice(&tok.to_le_bytes());
        }

        let estimated = input.full_k.len()
            + input.full_v.len()
            + mtp_k.len()
            + mtp_v.len()
            + mtp_last_hc.len()
            + input.ssm.len()
            + input.conv.len()
            + ple_conv.len()
            + prompt_raw.len()
            + 9 * PAYLOAD_SECTION_ALIGN;
        let mut payload = Vec::with_capacity(estimated);

        let full_k_bytes = append_aligned_section(&mut payload, input.full_k);
        let full_v_bytes = append_aligned_section(&mut payload, input.full_v);
        let mtp_k_bytes = append_aligned_section(&mut payload, mtp_k);
        let mtp_v_bytes = append_aligned_section(&mut payload, mtp_v);
        let mtp_last_hc_bytes = if mtp_last_hc.is_empty() {
            SectionSpan::default()
        } else {
            append_aligned_section(&mut payload, mtp_last_hc)
        };
        let ssm_bytes = append_aligned_section(&mut payload, input.ssm);
        let conv_bytes = append_aligned_section(&mut payload, input.conv);
        let ple_conv_bytes = append_aligned_section(&mut payload, ple_conv);
        let prompt_tokens_bytes = append_aligned_section(&mut payload, &prompt_raw);

        let prompt_hash_fnv1a64 = fnv1a64_tokens(input.prompt_tokens);
        let payload_checksum_crc32c = Some(crc32c_parallel(&payload));
        let payload_checksum_fnv1a64 = fnv1a64_bytes(&payload);

        let header = StateSnapshotHeader {
            version: STATE_SNAPSHOT_VERSION,
            tool_id: input.tool_id,
            release: input.release,
            prompt_hash_fnv1a64,
            prompt_token_len: input.prompt_tokens.len(),
            next_rope_pos: input.next_rope_pos,
            kv_dtype: input.kv_dtype,
            num_full_layers: input.num_full_layers,
            has_mtp_kv,
            num_linear_layers: input.num_linear_layers,
            has_ple_conv,
            full_k_bytes,
            full_v_bytes,
            mtp_k_bytes,
            mtp_v_bytes,
            mtp_last_hc_bytes,
            ssm_bytes,
            conv_bytes,
            ple_conv_bytes,
            prompt_tokens_bytes,
            payload_checksum_fnv1a64,
            payload_checksum_crc32c,
            weights_fingerprint: 0,
            qsa_pooled_k_bytes: SectionSpan::default(),
            qsa_valid_len: 0,
        };

        let header_json_len = header.to_json().len();
        let total_header = HEADER_PREFIX_BYTES + header_json_len;
        if total_header > HEADER_BOUNDARY_BYTES {
            return Err(StateSnapshotError::HeaderTooLarge {
                actual: total_header,
                limit: HEADER_BOUNDARY_BYTES,
            });
        }

        Ok(Self {
            header,
            payload,
            prompt_tokens: input.prompt_tokens.to_vec(),
            zeroize_on_drop: false,
        })
    }

    /// Marks this state (and every clone made from it) to zeroize its plaintext on drop.
    pub fn with_zeroize_on_drop(mut self) -> Self {
        self.zeroize_on_drop = true;
        self
    }

    /// Whether this state zeroizes its plaintext on drop (it holds blind-run data).
    pub fn zeroizes_on_drop(&self) -> bool {
        self.zeroize_on_drop
    }

    /// Overwrites every tensor byte and prompt token with zeros. Lengths and the header are kept,
    /// so the state stays well-formed but carries no customer data.
    pub fn zeroize_payload(&mut self) {
        self.payload.as_mut_slice().zeroize();
        self.prompt_tokens.as_mut_slice().zeroize();
    }

    /// Stamps the weights + kernels fingerprint that produced this state into its header.
    /// Fast in-RAM builder for ephemeral L2 session restores (`decode_session_payload`):
    /// packs all sections plus optional `qsa_pooled_k` in a single allocation and skips the
    /// two redundant byte-by-byte serial FNV-1a64 + CRC32C passes over 100+ MiB of host RAM
    /// (on-disk SSD reads already verified hardware CRC32C before calling this).
    pub fn build_ephemeral(
        input: FrozenToolStateInput<'_>,
        qsa: Option<(&[u8], usize)>,
    ) -> Result<Self, StateSnapshotError> {
        if input.tool_id.trim().is_empty() {
            return Err(StateSnapshotError::InvalidInput(
                "tool_id must not be empty".into(),
            ));
        }
        if input.release.trim().is_empty() {
            return Err(StateSnapshotError::InvalidInput(
                "release must not be empty".into(),
            ));
        }
        if input.prompt_tokens.is_empty() {
            return Err(StateSnapshotError::InvalidInput(
                "prompt_tokens must not be empty".into(),
            ));
        }
        let mtp_k = input.mtp_k.unwrap_or(&[]);
        let mtp_v = input.mtp_v.unwrap_or(&[]);
        let mtp_last_hc = input.mtp_last_hc.unwrap_or(&[]);
        let has_mtp_kv = !mtp_k.is_empty() || !mtp_v.is_empty();
        if has_mtp_kv && (mtp_k.is_empty() || mtp_v.is_empty()) {
            return Err(StateSnapshotError::InvalidInput(
                "mtp_k and mtp_v must either both be populated or both be empty".into(),
            ));
        }
        let ple_conv = input.ple_conv.unwrap_or(&[]);
        let has_ple_conv = !ple_conv.is_empty();
        let (qsa_slice, qsa_valid_len) = match qsa {
            Some((bytes, vlen)) if !bytes.is_empty() && vlen > 0 => (bytes, vlen),
            _ => (&[][..], 0usize),
        };
        let prompt_bytes_len = input
            .prompt_tokens
            .len()
            .checked_mul(4)
            .ok_or_else(|| StateSnapshotError::InvalidInput("prompt_tokens size overflow".into()))?;
        let mut prompt_raw = Zeroizing::new(Vec::with_capacity(prompt_bytes_len));
        for &tok in input.prompt_tokens {
            prompt_raw.extend_from_slice(&tok.to_le_bytes());
        }
        let estimated = input.full_k.len()
            + input.full_v.len()
            + mtp_k.len()
            + mtp_v.len()
            + mtp_last_hc.len()
            + input.ssm.len()
            + input.conv.len()
            + ple_conv.len()
            + prompt_raw.len()
            + qsa_slice.len()
            + 10 * PAYLOAD_SECTION_ALIGN;
        let mut payload = Vec::with_capacity(estimated);
        let full_k_bytes = append_aligned_section(&mut payload, input.full_k);
        let full_v_bytes = append_aligned_section(&mut payload, input.full_v);
        let mtp_k_bytes = append_aligned_section(&mut payload, mtp_k);
        let mtp_v_bytes = append_aligned_section(&mut payload, mtp_v);
        let mtp_last_hc_bytes = if mtp_last_hc.is_empty() {
            SectionSpan::default()
        } else {
            append_aligned_section(&mut payload, mtp_last_hc)
        };
        let ssm_bytes = append_aligned_section(&mut payload, input.ssm);
        let conv_bytes = append_aligned_section(&mut payload, input.conv);
        let ple_conv_bytes = append_aligned_section(&mut payload, ple_conv);
        let prompt_tokens_bytes = append_aligned_section(&mut payload, &prompt_raw);
        let qsa_pooled_k_bytes = if qsa_valid_len > 0 {
            append_aligned_section(&mut payload, qsa_slice)
        } else {
            SectionSpan::default()
        };
        let prompt_hash_fnv1a64 = fnv1a64_tokens(input.prompt_tokens);
        let header = StateSnapshotHeader {
            version: STATE_SNAPSHOT_VERSION,
            tool_id: input.tool_id,
            release: input.release,
            prompt_hash_fnv1a64,
            prompt_token_len: input.prompt_tokens.len(),
            next_rope_pos: input.next_rope_pos,
            kv_dtype: input.kv_dtype,
            num_full_layers: input.num_full_layers,
            num_linear_layers: input.num_linear_layers,
            has_mtp_kv,
            has_ple_conv,
            weights_fingerprint: 0,
            full_k_bytes,
            full_v_bytes,
            mtp_k_bytes,
            mtp_v_bytes,
            mtp_last_hc_bytes,
            ssm_bytes,
            conv_bytes,
            ple_conv_bytes,
            prompt_tokens_bytes,
            qsa_pooled_k_bytes,
            qsa_valid_len,
            payload_checksum_fnv1a64: 0,
            payload_checksum_crc32c: None,
        };
        Ok(Self {
            header,
            prompt_tokens: input.prompt_tokens.to_vec(),
            payload,
            zeroize_on_drop: false,
        })
    }

    pub fn with_weights_fingerprint(mut self, fingerprint: u64) -> Self {
        self.header.weights_fingerprint = fingerprint;
        self
    }

    /// Clones this frozen state under a new `(tool_id, release)` key while keeping its exact
    /// payload bytes, checksums, and `weights_fingerprint`.
    pub fn clone_with_key(&self, tool_id: String, release: String) -> Self {
        let mut header = self.header.clone();
        header.tool_id = tool_id;
        header.release = release;
        Self {
            header,
            prompt_tokens: self.prompt_tokens.clone(),
            payload: self.payload.clone(),
            zeroize_on_drop: self.zeroize_on_drop,
        }
    }

    /// Appends a compact BF16 QSA indexer pooled-K cache section (`[num_full_layers, blocks, 128]`)
    /// at 256-byte alignment and updates `qsa_valid_len` and `payload_checksum_fnv1a64`.
    pub fn with_qsa_pooled_k(
        mut self,
        qsa_pooled_k: &[u8],
        qsa_valid_len: usize,
    ) -> Result<Self, StateSnapshotError> {
        if qsa_pooled_k.is_empty() || qsa_valid_len == 0 {
            return Ok(self);
        }
        let span = append_aligned_section(&mut self.payload, qsa_pooled_k);
        self.header.qsa_pooled_k_bytes = span;
        self.header.qsa_valid_len = qsa_valid_len;
        self.header.payload_checksum_crc32c = Some(crc32c_parallel(&self.payload));
        self.header.payload_checksum_fnv1a64 = fnv1a64_bytes(&self.payload);
        let total_header = HEADER_PREFIX_BYTES + self.header.to_json().len();
        if total_header > HEADER_BOUNDARY_BYTES {
            return Err(StateSnapshotError::HeaderTooLarge {
                actual: total_header,
                limit: HEADER_BOUNDARY_BYTES,
            });
        }
        Ok(self)
    }

    pub fn qsa_pooled_k(&self) -> &[u8] {
        self.section(self.header.qsa_pooled_k_bytes)
    }

    pub fn qsa_valid_len(&self) -> usize {
        self.header.qsa_valid_len
    }

    pub fn header(&self) -> &StateSnapshotHeader {
        &self.header
    }

    pub fn payload(&self) -> &[u8] {
        &self.payload
    }

    pub fn host_bytes(&self) -> usize {
        HEADER_BOUNDARY_BYTES + self.payload.len()
    }

    fn section(&self, span: SectionSpan) -> &[u8] {
        &self.payload[span.offset..span.offset + span.len]
    }

    pub fn full_k(&self) -> &[u8] {
        self.section(self.header.full_k_bytes)
    }

    pub fn full_v(&self) -> &[u8] {
        self.section(self.header.full_v_bytes)
    }

    pub fn mtp_k(&self) -> &[u8] {
        self.section(self.header.mtp_k_bytes)
    }

    pub fn mtp_v(&self) -> &[u8] {
        self.section(self.header.mtp_v_bytes)
    }

    pub fn mtp_last_hc(&self) -> &[u8] {
        self.section(self.header.mtp_last_hc_bytes)
    }

    pub fn ssm(&self) -> &[u8] {
        self.section(self.header.ssm_bytes)
    }

    pub fn conv(&self) -> &[u8] {
        self.section(self.header.conv_bytes)
    }

    pub fn ple_conv(&self) -> &[u8] {
        self.section(self.header.ple_conv_bytes)
    }

    pub fn prompt_tokens(&self) -> &[i32] {
        &self.prompt_tokens
    }

    pub fn prompt_tokens_bytes(&self) -> &[u8] {
        self.section(self.header.prompt_tokens_bytes)
    }

    /// Exact prefix verification (length + FNV-1a 64-bit hash + token-by-token equality) so a
    /// stale or mismatched snapshot can never corrupt generation.
    pub fn matches_prefix(&self, tokens: &[i32]) -> bool {
        let len = self.header.prompt_token_len;
        if len == 0 || tokens.len() < len || self.prompt_tokens.len() != len {
            return false;
        }
        let prefix = &tokens[..len];
        fnv1a64_tokens(prefix) == self.header.prompt_hash_fnv1a64
            && prefix == self.prompt_tokens.as_slice()
    }

    /// Atomically persists the `.q4state` file (write sibling temp file, fsync, atomic rename).
    pub fn save_atomic(&self, path: &Path) -> Result<(), StateSnapshotError> {
        let json = self.header.to_json();
        let json_bytes = json.as_bytes();
        let total_header = HEADER_PREFIX_BYTES + json_bytes.len();
        if total_header > HEADER_BOUNDARY_BYTES {
            return Err(StateSnapshotError::HeaderTooLarge {
                actual: total_header,
                limit: HEADER_BOUNDARY_BYTES,
            });
        }

        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }

        let seq = ATOMIC_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("snapshot.q4state");
        let tmp_name = format!(".{file_name}.{}.{}.tmp", std::process::id(), seq);
        let tmp_path = match path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
            _ => PathBuf::from(tmp_name),
        };

        let write_result = (|| -> Result<(), StateSnapshotError> {
            let file = File::create(&tmp_path)?;
            let mut writer = BufWriter::new(file);

            let mut header_block = [0u8; HEADER_BOUNDARY_BYTES];
            header_block[0..8].copy_from_slice(&STATE_SNAPSHOT_MAGIC);
            header_block[8..12].copy_from_slice(&STATE_SNAPSHOT_VERSION.to_le_bytes());
            header_block[12..16].copy_from_slice(&(json_bytes.len() as u32).to_le_bytes());
            header_block[HEADER_PREFIX_BYTES..HEADER_PREFIX_BYTES + json_bytes.len()]
                .copy_from_slice(json_bytes);

            writer.write_all(&header_block)?;
            writer.write_all(&self.payload)?;
            writer.flush()?;
            let file = writer
                .into_inner()
                .map_err(|err| StateSnapshotError::Io(err.into_error()))?;
            file.sync_all()?;
            Ok(())
        })();

        if let Err(err) = write_result {
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }

        if let Err(err) = fs::rename(&tmp_path, path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(StateSnapshotError::Io(err));
        }

        Ok(())
    }

    /// Reads and validates only the 4 KiB header block without loading tensor payloads into RAM.
    pub fn load_header_only(path: &Path) -> Result<StateSnapshotHeader, StateSnapshotError> {
        let mut file = File::open(path)?;
        let mut header_block = [0u8; HEADER_BOUNDARY_BYTES];
        let mut read_total = 0usize;
        while read_total < HEADER_BOUNDARY_BYTES {
            let n = file.read(&mut header_block[read_total..])?;
            if n == 0 {
                return Err(StateSnapshotError::CorruptedSnapshot {
                    path: path.to_path_buf(),
                    reason: format!(
                        "file shorter than 4 KiB header boundary ({read_total} bytes)"
                    ),
                });
            }
            read_total += n;
        }
        parse_header_block(&header_block, path)
    }

    /// Loads a `.q4state` snapshot from disk using a single exact-sized payload allocation
    /// (zero `Vec` reallocations and zero duplicate payload copy), optionally verifying the full
    /// payload FNV-1a checksum.
    pub fn load_from_file(
        path: &Path,
        verify_checksum: bool,
    ) -> Result<Self, StateSnapshotError> {
        let mut file = File::open(path)?;
        let file_len = usize::try_from(file.metadata()?.len()).map_err(|_| {
            StateSnapshotError::CorruptedSnapshot {
                path: path.to_path_buf(),
                reason: "snapshot file exceeds addressable size".into(),
            }
        })?;
        if file_len < HEADER_BOUNDARY_BYTES {
            return Err(StateSnapshotError::CorruptedSnapshot {
                path: path.to_path_buf(),
                reason: format!(
                    "file shorter than 4 KiB header boundary ({file_len} bytes)"
                ),
            });
        }

        let mut header_block = [0u8; HEADER_BOUNDARY_BYTES];
        file.read_exact(&mut header_block).map_err(|err| {
            if err.kind() == std::io::ErrorKind::UnexpectedEof {
                StateSnapshotError::CorruptedSnapshot {
                    path: path.to_path_buf(),
                    reason: "file truncated before 4 KiB header boundary".into(),
                }
            } else {
                StateSnapshotError::Io(err)
            }
        })?;

        let header = parse_header_block(&header_block, path)?;
        let payload_len = file_len - HEADER_BOUNDARY_BYTES;
        let mut payload = vec![0u8; payload_len];
        file.read_exact(&mut payload).map_err(|err| {
            if err.kind() == std::io::ErrorKind::UnexpectedEof {
                StateSnapshotError::CorruptedSnapshot {
                    path: path.to_path_buf(),
                    reason: format!("file truncated while reading {payload_len}-byte payload"),
                }
            } else {
                StateSnapshotError::Io(err)
            }
        })?;

        if verify_checksum {
            if let Some(expected_crc) = header.payload_checksum_crc32c {
                let computed = crc32c_parallel(&payload);
                if computed != expected_crc {
                    return Err(StateSnapshotError::ChecksumMismatch {
                        path: path.to_path_buf(),
                        stored: u64::from(expected_crc),
                        computed: u64::from(computed),
                    });
                }
            } else {
                let computed = fnv1a64_bytes(&payload);
                if computed != header.payload_checksum_fnv1a64 {
                    return Err(StateSnapshotError::ChecksumMismatch {
                        path: path.to_path_buf(),
                        stored: header.payload_checksum_fnv1a64,
                        computed,
                    });
                }
            }
        }

        validate_header_spans(&header, payload.len(), path)?;

        let prompt_span = header.prompt_tokens_bytes;
        let prompt_raw = &payload[prompt_span.offset..prompt_span.offset + prompt_span.len];
        let mut prompt_tokens = Vec::with_capacity(header.prompt_token_len);
        for chunk in prompt_raw.chunks_exact(4) {
            prompt_tokens.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }

        let computed_prompt_hash = fnv1a64_tokens(&prompt_tokens);
        if computed_prompt_hash != header.prompt_hash_fnv1a64 {
            return Err(StateSnapshotError::CorruptedSnapshot {
                path: path.to_path_buf(),
                reason: format!(
                    "prompt token hash mismatch: header={:#018x}, decoded={computed_prompt_hash:#018x}",
                    header.prompt_hash_fnv1a64
                ),
            });
        }

        Ok(Self {
            header,
            payload,
            prompt_tokens,
            zeroize_on_drop: false,
        })
    }
}

/// Unique key identifying a tool snapshot by `(tool_id, release)`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ToolStateKey {
    pub tool_id: String,
    pub release: String,
}

impl ToolStateKey {
    pub fn new(tool_id: impl Into<String>, release: impl Into<String>) -> Self {
        Self {
            tool_id: tool_id.into(),
            release: release.into(),
        }
    }

    pub fn filename(&self) -> String {
        format!("{}_v{}.q4state", self.tool_id, self.release)
    }
}

#[derive(Debug, Clone)]
struct DiscoveredSnapshot {
    path: PathBuf,
    prompt_hash_fnv1a64: u64,
    prompt_token_len: usize,
}

#[derive(Debug)]
struct CachedSnapshot {
    state: Arc<FrozenToolState>,
    last_access_tick: u64,
    bytes: usize,
}

/// Manages a directory of `<tool>_v<release>.q4state` snapshots, an LRU host-RAM cache,
/// and active VRAM residency tracking.
#[derive(Debug)]
pub struct ToolStateBank {
    dir: PathBuf,
    max_host_bytes: usize,
    verify_checksum_on_load: bool,
    discovered: HashMap<ToolStateKey, DiscoveredSnapshot>,
    host_cache: HashMap<ToolStateKey, CachedSnapshot>,
    lru_order: BTreeSet<(u64, ToolStateKey)>,
    used_host_bytes: usize,
    tick: u64,
    active_vram_key: Option<ToolStateKey>,
    resident_vram_keys: Vec<ToolStateKey>,
    vram_budget_bytes: Option<usize>,
}

impl ToolStateBank {
    /// Opens a tool state directory, indexing all valid `.q4state` headers without loading payloads.
    pub fn open(
        dir: impl Into<PathBuf>,
        max_host_bytes: usize,
    ) -> Result<Self, StateSnapshotError> {
        let mut bank = Self {
            dir: dir.into(),
            max_host_bytes,
            verify_checksum_on_load: true,
            discovered: HashMap::new(),
            host_cache: HashMap::new(),
            lru_order: BTreeSet::new(),
            used_host_bytes: 0,
            tick: 0,
            active_vram_key: None,
            resident_vram_keys: Vec::new(),
            vram_budget_bytes: None,
        };
        if bank.dir.exists() {
            bank.refresh()?;
        }
        Ok(bank)
    }

    /// Configures whether disk loads verify the full payload FNV-1a checksum (default: `true`).
    pub fn with_verify_checksum(mut self, verify: bool) -> Self {
        self.verify_checksum_on_load = verify;
        self
    }

    /// Optionally configures a VRAM byte budget when multiple tool snapshots may stay resident concurrently.
    pub fn with_vram_budget_bytes(mut self, budget_bytes: usize) -> Self {
        self.vram_budget_bytes = Some(budget_bytes);
        self
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn max_host_bytes(&self) -> usize {
        self.max_host_bytes
    }

    pub fn used_host_bytes(&self) -> usize {
        self.used_host_bytes
    }

    pub fn discovered_count(&self) -> usize {
        self.discovered.len()
    }

    pub fn host_cached_count(&self) -> usize {
        self.host_cache.len()
    }

    /// Returns a deterministic list of all snapshots currently resident in host RAM cache.
    pub fn host_cached_snapshots(&self) -> Vec<(ToolStateKey, Arc<FrozenToolState>)> {
        let mut out: Vec<(ToolStateKey, Arc<FrozenToolState>)> = self
            .host_cache
            .iter()
            .map(|(k, v)| (k.clone(), Arc::clone(&v.state)))
            .collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    pub fn active_vram_key(&self) -> Option<&ToolStateKey> {
        self.active_vram_key.as_ref()
    }

    pub fn resident_vram_keys(&self) -> &[ToolStateKey] {
        &self.resident_vram_keys
    }

    pub fn is_vram_resident(&self, key: &ToolStateKey) -> bool {
        self.resident_vram_keys.iter().any(|k| k == key)
    }

    /// Marks `key` as the currently active snapshot in VRAM (replacing previous single-tool VRAM
    /// residency unless a multi-tool `vram_budget_bytes` fits multiple snapshots).
    pub fn mark_active_vram(&mut self, key: ToolStateKey) {
        self.active_vram_key = Some(key.clone());
        match self.vram_budget_bytes {
            None => {
                self.resident_vram_keys.clear();
                self.resident_vram_keys.push(key);
            }
            Some(budget) => {
                self.resident_vram_keys.retain(|k| k != &key);
                self.resident_vram_keys.push(key);
                let mut total = self.resident_vram_bytes();
                while total > budget && self.resident_vram_keys.len() > 1 {
                    self.resident_vram_keys.remove(0);
                    total = self.resident_vram_bytes();
                }
            }
        }
    }

    pub fn clear_active_vram(&mut self) {
        self.active_vram_key = None;
        self.resident_vram_keys.clear();
    }

    fn resident_vram_bytes(&self) -> usize {
        self.resident_vram_keys
            .iter()
            .map(|k| {
                self.host_cache
                    .get(k)
                    .map(|c| c.bytes)
                    .or_else(|| {
                        self.discovered
                            .get(k)
                            .and_then(|d| fs::metadata(&d.path).ok())
                            .map(|m| m.len() as usize)
                    })
                    .unwrap_or(0)
            })
            .sum()
    }

    /// Atomically saves a snapshot as `<tool>_v<release>.q4state`, indexes it, and caches it in host RAM.
    pub fn save_snapshot(&mut self, state: FrozenToolState) -> Result<PathBuf, StateSnapshotError> {
        fs::create_dir_all(&self.dir)?;
        let key = ToolStateKey::new(
            state.header().tool_id.clone(),
            state.header().release.clone(),
        );
        let path = self.dir.join(key.filename());
        state.save_atomic(&path)?;

        self.discovered.insert(
            key.clone(),
            DiscoveredSnapshot {
                path: path.clone(),
                prompt_hash_fnv1a64: state.header().prompt_hash_fnv1a64,
                prompt_token_len: state.header().prompt_token_len,
            },
        );
        let arc_state = Arc::new(state);
        self.cache_in_host_ram(key, arc_state);
        Ok(path)
    }

    /// Registers a baked snapshot in the in-memory index and host RAM cache first (so subsequent
    /// requests always match it even on read-only storage), then best-effort persists it to disk.
    pub fn save_or_register_in_memory(
        &mut self,
        state: FrozenToolState,
    ) -> (Option<PathBuf>, Option<StateSnapshotError>) {
        let key = ToolStateKey::new(
            state.header().tool_id.clone(),
            state.header().release.clone(),
        );
        let path = self.dir.join(key.filename());
        let persist_res = fs::create_dir_all(&self.dir)
            .map_err(StateSnapshotError::from)
            .and_then(|()| state.save_atomic(&path));

        self.discovered.insert(
            key.clone(),
            DiscoveredSnapshot {
                path: path.clone(),
                prompt_hash_fnv1a64: state.header().prompt_hash_fnv1a64,
                prompt_token_len: state.header().prompt_token_len,
            },
        );
        let arc_state = Arc::new(state);
        self.cache_in_host_ram(key, arc_state);

        match persist_res {
            Ok(()) => (Some(path), None),
            Err(err) => (None, Some(err)),
        }
    }

    /// Re-scans the directory for `.q4state` files and updates the header index.
    pub fn refresh(&mut self) -> Result<usize, StateSnapshotError> {
        if !self.dir.exists() {
            self.discovered.clear();
            return Ok(0);
        }

        let mut fresh = HashMap::new();
        for entry in fs::read_dir(&self.dir)? {
            let entry = entry?;
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if name.starts_with('.') || !name.ends_with(".q4state") {
                continue;
            }
            if !entry.metadata()?.is_file() {
                continue;
            }
            if let Ok(header) = FrozenToolState::load_header_only(&path) {
                let key = ToolStateKey::new(header.tool_id, header.release);
                fresh.insert(
                    key,
                    DiscoveredSnapshot {
                        path,
                        prompt_hash_fnv1a64: header.prompt_hash_fnv1a64,
                        prompt_token_len: header.prompt_token_len,
                    },
                );
            }
        }
        let count = fresh.len();
        self.discovered = fresh;
        Ok(count)
    }

    /// Loads all uncached discovered `.q4state` snapshots from disk in parallel via
    /// `std::thread::scope` into `host_cache` (respecting `max_host_bytes`), returning the number
    /// of snapshots newly loaded into host RAM.
    pub fn preload_all(&mut self, verify_checksum: bool) -> anyhow::Result<usize> {
        if self.max_host_bytes == 0 || self.discovered.is_empty() {
            return Ok(0);
        }

        let mut candidates: Vec<(ToolStateKey, PathBuf)> = self
            .discovered
            .iter()
            .filter(|(key, _)| !self.host_cache.contains_key(*key))
            .map(|(key, meta)| (key.clone(), meta.path.clone()))
            .collect();
        if candidates.is_empty() {
            return Ok(0);
        }
        candidates.sort_by(|a, b| a.0.cmp(&b.0));

        // Select only candidates that fit within `max_host_bytes` so we never waste disk I/O
        // loading snapshots that would immediately be skipped or evicted.
        let mut planned_bytes = self.used_host_bytes;
        let mut to_load: Vec<(ToolStateKey, PathBuf)> = Vec::new();
        for (key, path) in candidates {
            let file_bytes = usize::try_from(fs::metadata(&path)?.len()).unwrap_or(usize::MAX);
            if file_bytes > self.max_host_bytes {
                continue;
            }
            if planned_bytes.saturating_add(file_bytes) > self.max_host_bytes {
                continue;
            }
            planned_bytes = planned_bytes.saturating_add(file_bytes);
            to_load.push((key, path));
        }

        if to_load.is_empty() {
            return Ok(0);
        }

        let loaded: Vec<(ToolStateKey, Result<FrozenToolState, StateSnapshotError>)> =
            if to_load.len() == 1 {
                to_load
                    .into_iter()
                    .map(|(key, path)| {
                        let res = FrozenToolState::load_from_file(&path, verify_checksum);
                        (key, res)
                    })
                    .collect()
            } else {
                std::thread::scope(|scope| {
                    let handles: Vec<_> = to_load
                        .into_iter()
                        .map(|(key, path)| {
                            scope.spawn(move || {
                                let res = FrozenToolState::load_from_file(&path, verify_checksum);
                                (key, res)
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .map(|h| h.join().expect("state snapshot preload thread panicked"))
                        .collect()
                })
            };

        let mut ready = Vec::with_capacity(loaded.len());
        for (key, res) in loaded {
            ready.push((key, res?));
        }

        let mut newly_loaded = 0usize;
        for (key, state) in ready {
            let host_bytes = state.host_bytes();
            if host_bytes <= self.max_host_bytes {
                self.cache_in_host_ram(key, Arc::new(state));
                newly_loaded += 1;
            }
        }

        Ok(newly_loaded)
    }

    /// Resolves the best matching [`FrozenToolState`] for a request:
    /// 1. Checks explicit `(tool, release)` first (or latest matching release for `tool` when `release` is `None`).
    /// 2. Falls back to matching `prompt_tokens` prefix hash across all discovered snapshots.
    ///
    /// Every candidate is verified with exact token-by-token [`FrozenToolState::matches_prefix`] so
    /// a stale snapshot or hash collision can never be returned.
    /// Strict tool-scoped lookup without cross-tool fallback. Used for tenant-scoped hibernated
    /// `.q4state` snapshots so one tenant can never resolve another tenant's persisted state.
    pub fn resolve_exact_tool(
        &mut self,
        tool_id: &str,
        release: Option<&str>,
        prompt_tokens: &[i32],
    ) -> Option<Arc<FrozenToolState>> {
        if prompt_tokens.is_empty() {
            return None;
        }
        if let Some(rel) = release {
            let key = ToolStateKey::new(tool_id, rel);
            return self.try_load_matching(&key, prompt_tokens);
        }
        let mut candidates: Vec<(usize, ToolStateKey)> = self
            .discovered
            .iter()
            .filter_map(|(key, meta)| {
                if key.tool_id != tool_id
                    || meta.prompt_token_len == 0
                    || prompt_tokens.len() < meta.prompt_token_len
                {
                    return None;
                }
                let prefix_hash = fnv1a64_tokens(&prompt_tokens[..meta.prompt_token_len]);
                (prefix_hash == meta.prompt_hash_fnv1a64)
                    .then_some((meta.prompt_token_len, key.clone()))
            })
            .collect();
        candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
        for (_, key) in candidates {
            if let Some(state) = self.try_load_matching(&key, prompt_tokens) {
                return Some(state);
            }
        }
        None
    }

    pub fn resolve_for_request(
        &mut self,
        tool: Option<&str>,
        release: Option<&str>,
        prompt_tokens: &[i32],
    ) -> Option<Arc<FrozenToolState>> {
        if prompt_tokens.is_empty() {
            return None;
        }

        // 1. Explicit tool / release fast path
        if let Some(tool_id) = tool {
            if let Some(rel) = release {
                let key = ToolStateKey::new(tool_id, rel);
                if let Some(state) = self.try_load_matching(&key, prompt_tokens) {
                    return Some(state);
                }
            } else {
                let mut tool_candidates: Vec<ToolStateKey> = self
                    .discovered
                    .keys()
                    .filter(|k| k.tool_id == tool_id)
                    .cloned()
                    .collect();
                tool_candidates.sort_by(|a, b| b.release.cmp(&a.release));
                for key in tool_candidates {
                    if let Some(state) = self.try_load_matching(&key, prompt_tokens) {
                        return Some(state);
                    }
                }
            }
        }

        // 2. Fallback: prefix-hash match across all discovered snapshots (longest prefix first)
        let mut fallback_candidates: Vec<(usize, ToolStateKey)> = self
            .discovered
            .iter()
            .filter_map(|(key, meta)| {
                if meta.prompt_token_len == 0 || prompt_tokens.len() < meta.prompt_token_len {
                    return None;
                }
                let prefix_hash = fnv1a64_tokens(&prompt_tokens[..meta.prompt_token_len]);
                if prefix_hash == meta.prompt_hash_fnv1a64 {
                    Some((meta.prompt_token_len, key.clone()))
                } else {
                    None
                }
            })
            .collect();

        fallback_candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        for (_, key) in fallback_candidates {
            if let Some(state) = self.try_load_matching(&key, prompt_tokens) {
                return Some(state);
            }
        }

        None
    }

    fn try_load_matching(
        &mut self,
        key: &ToolStateKey,
        prompt_tokens: &[i32],
    ) -> Option<Arc<FrozenToolState>> {
        // Fast header-level hash pre-check before touching host cache or disk
        let meta = self.discovered.get(key)?;
        if meta.prompt_token_len == 0 || prompt_tokens.len() < meta.prompt_token_len {
            return None;
        }
        if fnv1a64_tokens(&prompt_tokens[..meta.prompt_token_len]) != meta.prompt_hash_fnv1a64 {
            return None;
        }

        // Check host-RAM cache first
        if self.host_cache.contains_key(key) {
            let state = self.touch_host_cache(key)?;
            return state.matches_prefix(prompt_tokens).then_some(state);
        }

        // Lazy load from disk
        let path = meta.path.clone();
        let loaded = FrozenToolState::load_from_file(&path, self.verify_checksum_on_load).ok()?;
        if !loaded.matches_prefix(prompt_tokens) {
            return None;
        }
        let arc_state = Arc::new(loaded);
        self.cache_in_host_ram(key.clone(), Arc::clone(&arc_state));
        Some(arc_state)
    }

    fn next_tick(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    fn touch_host_cache(&mut self, key: &ToolStateKey) -> Option<Arc<FrozenToolState>> {
        let new_tick = self.next_tick();
        let entry = self.host_cache.get_mut(key)?;
        let old_tick = entry.last_access_tick;
        entry.last_access_tick = new_tick;
        let state = Arc::clone(&entry.state);
        self.lru_order.remove(&(old_tick, key.clone()));
        self.lru_order.insert((new_tick, key.clone()));
        Some(state)
    }

    fn cache_in_host_ram(&mut self, key: ToolStateKey, state: Arc<FrozenToolState>) {
        let bytes = state.host_bytes();
        if bytes > self.max_host_bytes {
            return;
        }

        if let Some(prev) = self.host_cache.remove(&key) {
            self.lru_order.remove(&(prev.last_access_tick, key.clone()));
            self.used_host_bytes = self.used_host_bytes.saturating_sub(prev.bytes);
        }

        while self.used_host_bytes.saturating_add(bytes) > self.max_host_bytes {
            let Some((_, oldest_key)) = self.lru_order.pop_first() else {
                break;
            };
            if let Some(evicted) = self.host_cache.remove(&oldest_key) {
                self.used_host_bytes = self.used_host_bytes.saturating_sub(evicted.bytes);
            }
        }

        let now = self.next_tick();
        self.host_cache.insert(
            key.clone(),
            CachedSnapshot {
                state,
                last_access_tick: now,
                bytes,
            },
        );
        self.lru_order.insert((now, key));
        self.used_host_bytes = self.used_host_bytes.saturating_add(bytes);
    }
}

fn align_up(value: usize, align: usize) -> usize {
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}

fn append_aligned_section(payload: &mut Vec<u8>, bytes: &[u8]) -> SectionSpan {
    let aligned_offset = align_up(payload.len(), PAYLOAD_SECTION_ALIGN);
    if aligned_offset > payload.len() {
        payload.resize(aligned_offset, 0);
    }
    payload.extend_from_slice(bytes);
    SectionSpan {
        offset: aligned_offset,
        len: bytes.len(),
    }
}

fn parse_header_block(
    header_block: &[u8],
    path: &Path,
) -> Result<StateSnapshotHeader, StateSnapshotError> {
    if header_block.len() < HEADER_BOUNDARY_BYTES {
        return Err(StateSnapshotError::CorruptedSnapshot {
            path: path.to_path_buf(),
            reason: "header block shorter than 4 KiB".into(),
        });
    }
    if header_block[0..8] != STATE_SNAPSHOT_MAGIC {
        return Err(StateSnapshotError::CorruptedSnapshot {
            path: path.to_path_buf(),
            reason: "invalid .q4state magic header".into(),
        });
    }
    let version = u32::from_le_bytes(header_block[8..12].try_into().unwrap_or([0; 4]));
    if version != STATE_SNAPSHOT_VERSION {
        return Err(StateSnapshotError::CorruptedSnapshot {
            path: path.to_path_buf(),
            reason: format!("unsupported .q4state version {version}"),
        });
    }
    let json_len = u32::from_le_bytes(header_block[12..16].try_into().unwrap_or([0; 4])) as usize;
    let json_end = HEADER_PREFIX_BYTES
        .checked_add(json_len)
        .filter(|&end| end <= HEADER_BOUNDARY_BYTES)
        .ok_or_else(|| StateSnapshotError::CorruptedSnapshot {
            path: path.to_path_buf(),
            reason: format!("header JSON length {json_len} exceeds 4 KiB header boundary"),
        })?;

    let json_str = std::str::from_utf8(&header_block[HEADER_PREFIX_BYTES..json_end]).map_err(
        |err| StateSnapshotError::CorruptedSnapshot {
            path: path.to_path_buf(),
            reason: format!("header JSON is not valid UTF-8: {err}"),
        },
    )?;

    let header = StateSnapshotHeader::from_json(json_str).map_err(|err| {
        StateSnapshotError::CorruptedSnapshot {
            path: path.to_path_buf(),
            reason: format!("malformed header JSON: {err}"),
        }
    })?;

    if header.version != STATE_SNAPSHOT_VERSION {
        return Err(StateSnapshotError::CorruptedSnapshot {
            path: path.to_path_buf(),
            reason: format!(
                "JSON header version {} does not match binary version {STATE_SNAPSHOT_VERSION}",
                header.version
            ),
        });
    }

    Ok(header)
}

fn validate_header_spans(
    header: &StateSnapshotHeader,
    payload_len: usize,
    path: &Path,
) -> Result<(), StateSnapshotError> {
    let expected_prompt_bytes = header
        .prompt_token_len
        .checked_mul(4)
        .ok_or_else(|| StateSnapshotError::CorruptedSnapshot {
            path: path.to_path_buf(),
            reason: "prompt_token_len byte size overflow".into(),
        })?;
    if header.prompt_tokens_bytes.len != expected_prompt_bytes {
        return Err(StateSnapshotError::CorruptedSnapshot {
            path: path.to_path_buf(),
            reason: format!(
                "prompt_tokens_bytes len {} != prompt_token_len*4 ({expected_prompt_bytes})",
                header.prompt_tokens_bytes.len
            ),
        });
    }
    if !header.has_mtp_kv && (header.mtp_k_bytes.len != 0 || header.mtp_v_bytes.len != 0) {
        return Err(StateSnapshotError::CorruptedSnapshot {
            path: path.to_path_buf(),
            reason: "has_mtp_kv is false but MTP KV spans are non-empty".into(),
        });
    }
    if !header.has_ple_conv && header.ple_conv_bytes.len != 0 {
        return Err(StateSnapshotError::CorruptedSnapshot {
            path: path.to_path_buf(),
            reason: "has_ple_conv is false but ple_conv_bytes span is non-empty".into(),
        });
    }

    let mut non_empty: Vec<(usize, usize, &'static str)> = Vec::new();
    for (name, span) in header.all_spans() {
        if !span.offset.is_multiple_of(PAYLOAD_SECTION_ALIGN) {
            return Err(StateSnapshotError::CorruptedSnapshot {
                path: path.to_path_buf(),
                reason: format!(
                    "section {name} offset {} is not {PAYLOAD_SECTION_ALIGN}-byte aligned",
                    span.offset
                ),
            });
        }
        let end = span
            .offset
            .checked_add(span.len)
            .filter(|&e| e <= payload_len)
            .ok_or_else(|| StateSnapshotError::CorruptedSnapshot {
                path: path.to_path_buf(),
                reason: format!(
                    "section {name} [{}, +{}) exceeds payload length {payload_len}",
                    span.offset, span.len
                ),
            })?;
        if span.len > 0 {
            non_empty.push((span.offset, end, name));
        }
    }

    non_empty.sort_by_key(|&(start, _, _)| start);
    for pair in non_empty.windows(2) {
        let (_, prev_end, prev_name) = pair[0];
        let (next_start, _, next_name) = pair[1];
        if prev_end > next_start {
            return Err(StateSnapshotError::CorruptedSnapshot {
                path: path.to_path_buf(),
                reason: format!("sections {prev_name} and {next_name} overlap in payload"),
            });
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Zero-dependency RFC 8259 JSON encoder / parser for StateSnapshotHeader
// ---------------------------------------------------------------------------

fn push_json_escaped_str(out: &mut String, value: &str) {
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn push_kv_prefix(out: &mut String, key: &str, first: bool) {
    if !first {
        out.push(',');
    }
    push_json_escaped_str(out, key);
    out.push(':');
}

fn push_kv_str(out: &mut String, key: &str, value: &str, first: bool) {
    push_kv_prefix(out, key, first);
    push_json_escaped_str(out, value);
}

fn push_kv_u64(out: &mut String, key: &str, value: u64, first: bool) {
    use std::fmt::Write as _;
    push_kv_prefix(out, key, first);
    let _ = write!(out, "{value}");
}

fn push_kv_i64(out: &mut String, key: &str, value: i64, first: bool) {
    use std::fmt::Write as _;
    push_kv_prefix(out, key, first);
    let _ = write!(out, "{value}");
}

fn push_kv_bool(out: &mut String, key: &str, value: bool, first: bool) {
    push_kv_prefix(out, key, first);
    out.push_str(if value { "true" } else { "false" });
}

fn push_kv_span(out: &mut String, key: &str, span: SectionSpan) {
    use std::fmt::Write as _;
    push_kv_prefix(out, key, false);
    let _ = write!(out, "{{\"offset\":{},\"len\":{}}}", span.offset, span.len);
}

struct JsonParser<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            src: input.as_bytes(),
            pos: 0,
        }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.src.len()
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), String> {
        self.skip_ws();
        match self.peek() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            Some(other) => Err(format!(
                "expected '{}' at byte {}, found '{}'",
                expected as char, self.pos, other as char
            )),
            None => Err(format!(
                "unexpected EOF expecting '{}' at byte {}",
                expected as char, self.pos
            )),
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while let Some(b) = self.peek() {
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self
                        .peek()
                        .ok_or_else(|| "unexpected EOF in string escape".to_string())?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{08}'),
                        b'f' => out.push('\u{0C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                // UTF-16 surrogate pair
                                if self.src.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                    return Err("unpaired high surrogate in JSON string".into());
                                }
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err("invalid low surrogate in JSON string".into());
                                }
                                let combined = 0x1_0000
                                    + ((u32::from(code) - 0xD800) << 10)
                                    + (u32::from(low) - 0xDC00);
                                let ch = char::from_u32(combined)
                                    .ok_or_else(|| "invalid unicode scalar".to_string())?;
                                out.push(ch);
                            } else {
                                let ch = char::from_u32(u32::from(code))
                                    .ok_or_else(|| "invalid unicode escape".to_string())?;
                                out.push(ch);
                            }
                        }
                        other => {
                            return Err(format!("invalid JSON escape '\\{}'", other as char));
                        }
                    }
                }
                c if c < 0x20 => return Err("unescaped control character in JSON string".into()),
                _ => {
                    // Decode full UTF-8 character starting at self.pos - 1
                    let start = self.pos - 1;
                    let remaining = std::str::from_utf8(&self.src[start..])
                        .map_err(|_| "invalid UTF-8 inside JSON string".to_string())?;
                    let ch = remaining
                        .chars()
                        .next()
                        .ok_or_else(|| "unexpected EOF in UTF-8 char".to_string())?;
                    out.push(ch);
                    self.pos = start + ch.len_utf8();
                }
            }
        }
        Err("unterminated JSON string".into())
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.src.len() {
            return Err("truncated \\uXXXX escape".into());
        }
        let s = std::str::from_utf8(&self.src[self.pos..self.pos + 4])
            .map_err(|_| "invalid UTF-8 in \\uXXXX escape".to_string())?;
        let val = u16::from_str_radix(s, 16)
            .map_err(|_| format!("invalid hex escape '\\u{s}'"))?;
        self.pos += 4;
        Ok(val)
    }

    fn parse_u64(&mut self) -> Result<u64, String> {
        self.skip_ws();
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(format!("expected unsigned integer at byte {start}"));
        }
        let s = std::str::from_utf8(&self.src[start..self.pos])
            .map_err(|_| "invalid integer bytes".to_string())?;
        s.parse::<u64>()
            .map_err(|err| format!("invalid u64 '{s}': {err}"))
    }

    fn parse_i32(&mut self) -> Result<i32, String> {
        self.skip_ws();
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let digits_start = self.pos;
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == digits_start {
            return Err(format!("expected signed integer at byte {start}"));
        }
        let s = std::str::from_utf8(&self.src[start..self.pos])
            .map_err(|_| "invalid integer bytes".to_string())?;
        s.parse::<i32>()
            .map_err(|err| format!("invalid i32 '{s}': {err}"))
    }

    fn parse_usize(&mut self) -> Result<usize, String> {
        let v = self.parse_u64()?;
        usize::try_from(v).map_err(|_| format!("integer {v} overflows usize"))
    }

    fn parse_bool(&mut self) -> Result<bool, String> {
        self.skip_ws();
        if self.src[self.pos..].starts_with(b"true") {
            self.pos += 4;
            Ok(true)
        } else if self.src[self.pos..].starts_with(b"false") {
            self.pos += 5;
            Ok(false)
        } else {
            Err(format!("expected boolean at byte {}", self.pos))
        }
    }

    fn parse_span(&mut self) -> Result<SectionSpan, String> {
        self.expect_byte(b'{')?;
        let mut offset = None;
        let mut len = None;
        self.skip_ws();
        if self.peek() != Some(b'}') {
            loop {
                let key = self.parse_string()?;
                self.expect_byte(b':')?;
                match key.as_str() {
                    "offset" => offset = Some(self.parse_usize()?),
                    "len" => len = Some(self.parse_usize()?),
                    other => return Err(format!("unknown SectionSpan field '{other}'")),
                }
                self.skip_ws();
                if self.peek() == Some(b',') {
                    self.pos += 1;
                    continue;
                }
                break;
            }
        }
        self.expect_byte(b'}')?;
        Ok(SectionSpan {
            offset: offset.ok_or_else(|| "missing SectionSpan.offset".to_string())?,
            len: len.ok_or_else(|| "missing SectionSpan.len".to_string())?,
        })
    }

    fn parse_header(&mut self) -> Result<StateSnapshotHeader, String> {
        self.expect_byte(b'{')?;

        let mut version = None;
        let mut tool_id = None;
        let mut release = None;
        let mut prompt_hash_fnv1a64 = None;
        let mut prompt_token_len = None;
        let mut next_rope_pos = None;
        let mut kv_dtype = None;
        let mut num_full_layers = None;
        let mut has_mtp_kv = None;
        let mut num_linear_layers = None;
        let mut has_ple_conv = None;
        let mut full_k_bytes = None;
        let mut full_v_bytes = None;
        let mut mtp_k_bytes = None;
        let mut mtp_v_bytes = None;
        let mut mtp_last_hc_bytes = None;
        let mut ssm_bytes = None;
        let mut conv_bytes = None;
        let mut ple_conv_bytes = None;
        let mut prompt_tokens_bytes = None;
        let mut payload_checksum_fnv1a64 = None;
        let mut payload_checksum_crc32c = None;
        let mut weights_fingerprint = None;
        let mut qsa_pooled_k_bytes = None;
        let mut qsa_valid_len = None;

        self.skip_ws();
        if self.peek() != Some(b'}') {
            loop {
                let key = self.parse_string()?;
                self.expect_byte(b':')?;
                match key.as_str() {
                    "version" => {
                        let v = self.parse_u64()?;
                        version = Some(
                            u32::try_from(v).map_err(|_| format!("version {v} overflows u32"))?,
                        );
                    }
                    "tool_id" => tool_id = Some(self.parse_string()?),
                    "release" => release = Some(self.parse_string()?),
                    "prompt_hash_fnv1a64" => prompt_hash_fnv1a64 = Some(self.parse_u64()?),
                    "prompt_token_len" => prompt_token_len = Some(self.parse_usize()?),
                    "next_rope_pos" => next_rope_pos = Some(self.parse_i32()?),
                    "kv_dtype" => {
                        let s = self.parse_string()?;
                        kv_dtype = Some(match s.as_str() {
                            "BF16" => KvCacheDType::BF16,
                            "FP8E4M3" => KvCacheDType::FP8E4M3,
                            other => return Err(format!("unknown kv_dtype '{other}'")),
                        });
                    }
                    "num_full_layers" => num_full_layers = Some(self.parse_usize()?),
                    "has_mtp_kv" => has_mtp_kv = Some(self.parse_bool()?),
                    "num_linear_layers" => num_linear_layers = Some(self.parse_usize()?),
                    "has_ple_conv" => has_ple_conv = Some(self.parse_bool()?),
                    "full_k_bytes" => full_k_bytes = Some(self.parse_span()?),
                    "full_v_bytes" => full_v_bytes = Some(self.parse_span()?),
                    "mtp_k_bytes" => mtp_k_bytes = Some(self.parse_span()?),
                    "mtp_v_bytes" => mtp_v_bytes = Some(self.parse_span()?),
                    "mtp_last_hc_bytes" => mtp_last_hc_bytes = Some(self.parse_span()?),
                    "ssm_bytes" => ssm_bytes = Some(self.parse_span()?),
                    "conv_bytes" => conv_bytes = Some(self.parse_span()?),
                    "ple_conv_bytes" => ple_conv_bytes = Some(self.parse_span()?),
                    "prompt_tokens_bytes" => prompt_tokens_bytes = Some(self.parse_span()?),
                    "payload_checksum_fnv1a64" => {
                        payload_checksum_fnv1a64 = Some(self.parse_u64()?)
                    }
                    "payload_checksum_crc32c" => {
                        let v = self.parse_u64()?;
                        let crc = u32::try_from(v)
                            .map_err(|_| format!("payload_checksum_crc32c {v} overflows u32"))?;
                        payload_checksum_crc32c = Some(crc);
                    }
                    "weights_fingerprint" => weights_fingerprint = Some(self.parse_u64()?),
                    "qsa_pooled_k_bytes" => qsa_pooled_k_bytes = Some(self.parse_span()?),
                    "qsa_valid_len" => qsa_valid_len = Some(self.parse_usize()?),
                    other => return Err(format!("unknown header field '{other}'")),
                }

                self.skip_ws();
                if self.peek() == Some(b',') {
                    self.pos += 1;
                    continue;
                }
                break;
            }
        }
        self.expect_byte(b'}')?;

        Ok(StateSnapshotHeader {
            version: version.ok_or_else(|| "missing field 'version'".to_string())?,
            tool_id: tool_id.ok_or_else(|| "missing field 'tool_id'".to_string())?,
            release: release.ok_or_else(|| "missing field 'release'".to_string())?,
            prompt_hash_fnv1a64: prompt_hash_fnv1a64
                .ok_or_else(|| "missing field 'prompt_hash_fnv1a64'".to_string())?,
            prompt_token_len: prompt_token_len
                .ok_or_else(|| "missing field 'prompt_token_len'".to_string())?,
            next_rope_pos: next_rope_pos
                .ok_or_else(|| "missing field 'next_rope_pos'".to_string())?,
            kv_dtype: kv_dtype.ok_or_else(|| "missing field 'kv_dtype'".to_string())?,
            num_full_layers: num_full_layers
                .ok_or_else(|| "missing field 'num_full_layers'".to_string())?,
            has_mtp_kv: has_mtp_kv.ok_or_else(|| "missing field 'has_mtp_kv'".to_string())?,
            num_linear_layers: num_linear_layers
                .ok_or_else(|| "missing field 'num_linear_layers'".to_string())?,
            has_ple_conv: has_ple_conv.ok_or_else(|| "missing field 'has_ple_conv'".to_string())?,
            full_k_bytes: full_k_bytes.ok_or_else(|| "missing field 'full_k_bytes'".to_string())?,
            full_v_bytes: full_v_bytes.ok_or_else(|| "missing field 'full_v_bytes'".to_string())?,
            mtp_k_bytes: mtp_k_bytes.ok_or_else(|| "missing field 'mtp_k_bytes'".to_string())?,
            mtp_v_bytes: mtp_v_bytes.ok_or_else(|| "missing field 'mtp_v_bytes'".to_string())?,
            mtp_last_hc_bytes: mtp_last_hc_bytes.unwrap_or_default(),
            ssm_bytes: ssm_bytes.ok_or_else(|| "missing field 'ssm_bytes'".to_string())?,
            conv_bytes: conv_bytes.ok_or_else(|| "missing field 'conv_bytes'".to_string())?,
            ple_conv_bytes: ple_conv_bytes
                .ok_or_else(|| "missing field 'ple_conv_bytes'".to_string())?,
            prompt_tokens_bytes: prompt_tokens_bytes
                .ok_or_else(|| "missing field 'prompt_tokens_bytes'".to_string())?,
            payload_checksum_fnv1a64: payload_checksum_fnv1a64
                .ok_or_else(|| "missing field 'payload_checksum_fnv1a64'".to_string())?,
            payload_checksum_crc32c,
            weights_fingerprint: weights_fingerprint.unwrap_or_default(),
            qsa_pooled_k_bytes: qsa_pooled_k_bytes.unwrap_or_default(),
            qsa_valid_len: qsa_valid_len.unwrap_or_default(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "qwen4_state_snap_{label}_{}_{}",
                std::process::id(),
                seq
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn make_sample_state(
        tool_id: &str,
        release: &str,
        seed: u8,
        token_base: i32,
    ) -> FrozenToolState {
        let prompt_tokens: Vec<i32> = (0..64).map(|i| token_base + i).collect();
        let full_k: Vec<u8> = (0..513).map(|i| seed.wrapping_add(i as u8)).collect();
        let full_v: Vec<u8> = (0..517)
            .map(|i| seed.wrapping_mul(3).wrapping_add(i as u8))
            .collect();
        let mtp_k: Vec<u8> = (0..131)
            .map(|i| seed.wrapping_add(10).wrapping_add(i as u8))
            .collect();
        let mtp_v: Vec<u8> = (0..137)
            .map(|i| seed.wrapping_add(20).wrapping_add(i as u8))
            .collect();
        let ssm: Vec<u8> = (0..1029)
            .map(|i| seed.wrapping_add(30).wrapping_add(i as u8))
            .collect();
        let conv: Vec<u8> = (0..261)
            .map(|i| seed.wrapping_add(40).wrapping_add(i as u8))
            .collect();
        let ple_conv: Vec<u8> = (0..73)
            .map(|i| seed.wrapping_add(50).wrapping_add(i as u8))
            .collect();

        FrozenToolState::build(FrozenToolStateInput {
            tool_id: tool_id.to_string(),
            release: release.to_string(),
            prompt_tokens: &prompt_tokens,
            next_rope_pos: prompt_tokens.len() as i32,
            kv_dtype: KvCacheDType::FP8E4M3,
            num_full_layers: 10,
            num_linear_layers: 30,
            full_k: &full_k,
            full_v: &full_v,
            mtp_k: Some(&mtp_k),
            mtp_v: Some(&mtp_v),
            mtp_last_hc: None,
            ssm: &ssm,
            conv: &conv,
            ple_conv: Some(&ple_conv),
        })
        .unwrap()
    }

    #[test]
    fn snapshot_roundtrip_preserves_header_and_256_byte_aligned_sections() {
        let dir = TempDir::new("roundtrip");
        let path = dir.path().join("planner_v2.0.0.q4state");
        let built = make_sample_state("planner", "2.0.0", 7, 1000);

        let h = built.header();
        assert_eq!(h.version, STATE_SNAPSHOT_VERSION);
        assert_eq!(h.tool_id, "planner");
        assert_eq!(h.release, "2.0.0");
        assert_eq!(h.prompt_token_len, 64);
        assert_eq!(h.next_rope_pos, 64);
        assert_eq!(h.kv_dtype, KvCacheDType::FP8E4M3);
        assert_eq!(h.num_full_layers, 10);
        assert_eq!(h.num_linear_layers, 30);
        assert!(h.has_mtp_kv);
        assert!(h.has_ple_conv);

        for span in [
            h.full_k_bytes,
            h.full_v_bytes,
            h.mtp_k_bytes,
            h.mtp_v_bytes,
            h.ssm_bytes,
            h.conv_bytes,
            h.ple_conv_bytes,
            h.prompt_tokens_bytes,
        ] {
            assert_eq!(span.offset % PAYLOAD_SECTION_ALIGN, 0);
        }

        built.save_atomic(&path).unwrap();

        let raw = fs::read(&path).unwrap();
        assert!(raw.len() > HEADER_BOUNDARY_BYTES);
        assert_eq!(&raw[0..8], &STATE_SNAPSHOT_MAGIC);
        assert_eq!(
            u32::from_le_bytes(raw[8..12].try_into().unwrap()),
            STATE_SNAPSHOT_VERSION
        );
        let json_len = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
        assert!(16 + json_len <= HEADER_BOUNDARY_BYTES);
        assert!(
            raw[16 + json_len..HEADER_BOUNDARY_BYTES]
                .iter()
                .all(|&b| b == 0)
        );

        let loaded = FrozenToolState::load_from_file(&path, true).unwrap();
        assert_eq!(loaded.header(), built.header());
        assert_eq!(loaded.full_k(), built.full_k());
        assert_eq!(loaded.full_v(), built.full_v());
        assert_eq!(loaded.mtp_k(), built.mtp_k());
        assert_eq!(loaded.mtp_v(), built.mtp_v());
        assert_eq!(loaded.ssm(), built.ssm());
        assert_eq!(loaded.conv(), built.conv());
        assert_eq!(loaded.ple_conv(), built.ple_conv());
        assert_eq!(loaded.prompt_tokens(), built.prompt_tokens());
    }

    #[test]
    fn snapshot_without_optional_mtp_and_ple_sections_roundtrips() {
        let dir = TempDir::new("optional");
        let path = dir.path().join("chat-assistant_v2.0.0.q4state");
        let tokens = vec![10, 20, 30, 40];
        let built = FrozenToolState::build(FrozenToolStateInput {
            tool_id: "chat-assistant".to_string(),
            release: "2.0.0".to_string(),
            prompt_tokens: &tokens,
            next_rope_pos: 4,
            kv_dtype: KvCacheDType::BF16,
            num_full_layers: 10,
            num_linear_layers: 30,
            full_k: &[1, 2, 3, 4],
            full_v: &[5, 6, 7, 8],
            mtp_k: None,
            mtp_v: None,
            mtp_last_hc: None,
            ssm: &[9, 10],
            conv: &[11, 12],
            ple_conv: None,
        })
        .unwrap();

        assert!(!built.header().has_mtp_kv);
        assert!(!built.header().has_ple_conv);
        assert!(built.mtp_k().is_empty());
        assert!(built.mtp_v().is_empty());
        assert!(built.ple_conv().is_empty());

        built.save_atomic(&path).unwrap();
        let loaded = FrozenToolState::load_from_file(&path, true).unwrap();
        assert_eq!(loaded.header().kv_dtype, KvCacheDType::BF16);
        assert!(!loaded.header().has_mtp_kv);
        assert!(!loaded.header().has_ple_conv);
        assert!(loaded.mtp_k().is_empty());
        assert!(loaded.ple_conv().is_empty());
        assert_eq!(loaded.prompt_tokens(), &tokens);
    }

    #[test]
    fn matches_prefix_enforces_exact_length_hash_and_tokens() {
        let state = make_sample_state("reviewer", "2.0.0", 3, 2000);
        let exact = state.prompt_tokens().to_vec();

        assert!(state.matches_prefix(&exact));

        let mut with_user = exact.clone();
        with_user.extend_from_slice(&[9991, 9992, 9993]);
        assert!(state.matches_prefix(&with_user));

        assert!(!state.matches_prefix(&exact[..exact.len() - 1]));

        let mut mutated = with_user.clone();
        mutated[17] ^= 1;
        assert!(!state.matches_prefix(&mutated));
    }

    #[test]
    fn load_rejects_corrupted_checksum_bad_magic_and_truncation() {
        let dir = TempDir::new("corrupt");
        let path = dir.path().join("planner_v2.0.0.q4state");
        let state = make_sample_state("planner", "2.0.0", 11, 3000);
        state.save_atomic(&path).unwrap();

        let mut bytes = fs::read(&path).unwrap();
        bytes[HEADER_BOUNDARY_BYTES] ^= 0xFF;
        fs::write(&path, &bytes).unwrap();

        let err = FrozenToolState::load_from_file(&path, true).unwrap_err();
        assert!(matches!(err, StateSnapshotError::ChecksumMismatch { .. }));

        let unchecked = FrozenToolState::load_from_file(&path, false).unwrap();
        assert_eq!(unchecked.header().tool_id, "planner");

        let mut bad_magic = fs::read(&path).unwrap();
        bad_magic[0..4].copy_from_slice(b"NOPE");
        fs::write(&path, &bad_magic).unwrap();
        assert!(matches!(
            FrozenToolState::load_from_file(&path, true).unwrap_err(),
            StateSnapshotError::CorruptedSnapshot { .. }
        ));

        fs::write(&path, &bad_magic[..128]).unwrap();
        assert!(matches!(
            FrozenToolState::load_from_file(&path, true).unwrap_err(),
            StateSnapshotError::CorruptedSnapshot { .. }
        ));
    }

    #[test]
    fn tool_state_bank_resolves_explicit_fallback_host_lru_and_vram_state() {
        let dir = TempDir::new("bank");
        let planner = make_sample_state("planner", "2.0.0", 1, 10_000);
        let reviewer = make_sample_state("reviewer", "2.0.0", 2, 20_000);
        let ask = make_sample_state("chat-assistant", "2.0.0", 3, 30_000);

        let one_size = planner.host_bytes();
        let max_host = one_size * 2;

        let mut writer_bank = ToolStateBank::open(dir.path(), max_host * 4).unwrap();
        let planner_path = writer_bank.save_snapshot(planner.clone()).unwrap();
        assert_eq!(
            planner_path.file_name().and_then(|n| n.to_str()),
            Some("planner_v2.0.0.q4state")
        );
        writer_bank.save_snapshot(reviewer.clone()).unwrap();
        writer_bank.save_snapshot(ask.clone()).unwrap();

        let mut bank = ToolStateBank::open(dir.path(), max_host).unwrap();
        assert_eq!(bank.discovered_count(), 3);
        assert_eq!(bank.host_cached_count(), 0);
        assert_eq!(bank.active_vram_key(), None);

        let mut planner_req = planner.prompt_tokens().to_vec();
        planner_req.extend_from_slice(&[555, 556]);
        let mut reviewer_req = reviewer.prompt_tokens().to_vec();
        reviewer_req.extend_from_slice(&[666, 667]);
        let mut ask_req = ask.prompt_tokens().to_vec();
        ask_req.extend_from_slice(&[777, 778]);

        let resolved = bank
            .resolve_for_request(Some("planner"), Some("2.0.0"), &planner_req)
            .expect("explicit planner hit");
        assert_eq!(resolved.header().tool_id, "planner");
        assert_eq!(bank.host_cached_count(), 1);

        let resolved_sg = bank
            .resolve_for_request(Some("planner"), Some("2.0.0"), &reviewer_req)
            .expect("prefix fallback to reviewer");
        assert_eq!(resolved_sg.header().tool_id, "reviewer");
        assert_eq!(bank.host_cached_count(), 2);
        assert!(bank.used_host_bytes() <= max_host);

        let resolved_ask = bank
            .resolve_for_request(None, None, &ask_req)
            .expect("prefix fallback to chat-assistant");
        assert_eq!(resolved_ask.header().tool_id, "chat-assistant");
        assert_eq!(bank.host_cached_count(), 2);
        assert!(bank.used_host_bytes() <= max_host);

        let reloaded_planner = bank
            .resolve_for_request(Some("planner"), None, &planner_req)
            .expect("planner reloaded from disk");
        assert_eq!(reloaded_planner.full_k(), planner.full_k());

        assert!(bank.resolve_for_request(None, None, &[1, 2, 3, 4]).is_none());

        let key_planner = ToolStateKey::new("planner", "2.0.0");
        let key_sg = ToolStateKey::new("reviewer", "2.0.0");
        bank.mark_active_vram(key_planner.clone());
        assert_eq!(bank.active_vram_key(), Some(&key_planner));
        assert!(bank.is_vram_resident(&key_planner));
        bank.mark_active_vram(key_sg.clone());
        assert_eq!(bank.active_vram_key(), Some(&key_sg));
        assert!(!bank.is_vram_resident(&key_planner));
        assert!(bank.is_vram_resident(&key_sg));
        bank.clear_active_vram();
        assert_eq!(bank.active_vram_key(), None);
        assert!(bank.resident_vram_keys().is_empty());
    }

    #[test]
    fn header_json_roundtrip_handles_escaped_characters() {
        let mut state = make_sample_state("custom\"tool\\v1", "2.0.0-beta\n1", 5, 42);
        let json = state.header().to_json();
        let parsed = StateSnapshotHeader::from_json(&json).unwrap();
        assert_eq!(&parsed, state.header());
        state.header.release = "2.0.0".to_string();
        assert_eq!(state.header().release, "2.0.0");
    }

    #[test]
    fn snapshot_persists_mtp_last_hc_and_parses_legacy_headers_without_it() {
        let dir = TempDir::new("mtp_last_hc");
        let path = dir.path().join("planner_mtp_hc.q4state");
        let tokens = vec![10, 20, 30, 40];
        let mtp_last_hc: Vec<u8> = (0..32768).map(|i| ((i * 13 + 5) & 0xFF) as u8).collect();
        let built = FrozenToolState::build(FrozenToolStateInput {
            tool_id: "planner".to_string(),
            release: "2.0.0".to_string(),
            prompt_tokens: &tokens,
            next_rope_pos: 4,
            kv_dtype: KvCacheDType::FP8E4M3,
            num_full_layers: 10,
            num_linear_layers: 30,
            full_k: &[1, 2, 3, 4],
            full_v: &[5, 6, 7, 8],
            mtp_k: Some(&[9, 10]),
            mtp_v: Some(&[11, 12]),
            mtp_last_hc: Some(&mtp_last_hc),
            ssm: &[13, 14],
            conv: &[15, 16],
            ple_conv: Some(&[17, 18]),
        })
        .unwrap();

        assert_eq!(
            built.header().mtp_last_hc_bytes.offset % PAYLOAD_SECTION_ALIGN,
            0
        );
        assert_eq!(built.mtp_last_hc(), mtp_last_hc.as_slice());

        built.save_atomic(&path).unwrap();
        let loaded = FrozenToolState::load_from_file(&path, true).unwrap();
        assert_eq!(loaded.mtp_last_hc(), mtp_last_hc.as_slice());

        // Legacy v1 JSON header without `mtp_last_hc_bytes` must still parse cleanly with empty span.
        let legacy_json = built
            .header()
            .to_json()
            .replace(
                &format!(
                    ",\"mtp_last_hc_bytes\":{{\"offset\":{},\"len\":{}}}",
                    built.header().mtp_last_hc_bytes.offset,
                    built.header().mtp_last_hc_bytes.len
                ),
                "",
            );
        assert!(!legacy_json.contains("mtp_last_hc_bytes"));
        let parsed_legacy = StateSnapshotHeader::from_json(&legacy_json).unwrap();
        assert_eq!(parsed_legacy.mtp_last_hc_bytes, SectionSpan::default());
    }

    #[test]
    fn load_from_file_uses_exact_payload_allocation_and_preload_all_respects_budget() {
        let dir = TempDir::new("preload_all");
        let planner = make_sample_state("planner", "2.0.0", 1, 10_000);
        let reviewer = make_sample_state("reviewer", "2.0.0", 2, 20_000);
        let ask = make_sample_state("chat-assistant", "2.0.0", 3, 30_000);
        let one_size = planner.host_bytes();

        let mut writer = ToolStateBank::open(dir.path(), one_size * 10).unwrap();
        let planner_path = writer.save_snapshot(planner.clone()).unwrap();
        writer.save_snapshot(reviewer.clone()).unwrap();
        writer.save_snapshot(ask.clone()).unwrap();

        // Single exact-sized allocation in load_from_file (no Vec growth slack).
        let loaded = FrozenToolState::load_from_file(&planner_path, true).unwrap();
        assert_eq!(loaded.payload.capacity(), loaded.payload.len());
        assert_eq!(loaded.full_k(), planner.full_k());

        // Preload all 3 states in parallel when budget fits all 3.
        let mut bank = ToolStateBank::open(dir.path(), one_size * 4).unwrap();
        assert_eq!(bank.discovered_count(), 3);
        assert_eq!(bank.host_cached_count(), 0);

        let loaded_count = bank.preload_all(true).unwrap();
        assert_eq!(loaded_count, 3);
        assert_eq!(bank.host_cached_count(), 3);
        assert_eq!(bank.used_host_bytes(), one_size * 3);

        // Calling preload_all again is a fast no-op (all already resident).
        assert_eq!(bank.preload_all(true).unwrap(), 0);
        assert_eq!(bank.host_cached_count(), 3);

        // Resolving after preload hits host_cache with exact data.
        let resolved = bank
            .resolve_for_request(Some("reviewer"), Some("2.0.0"), reviewer.prompt_tokens())
            .expect("preloaded reviewer hit");
        assert_eq!(resolved.full_v(), reviewer.full_v());

        // Respects max_host_bytes when budget only fits 2 of 3 snapshots.
        let mut tight_bank = ToolStateBank::open(dir.path(), one_size * 2).unwrap();
        let tight_loaded = tight_bank.preload_all(false).unwrap();
        assert_eq!(tight_loaded, 2);
        assert_eq!(tight_bank.host_cached_count(), 2);
        assert!(tight_bank.used_host_bytes() <= one_size * 2);

        // Zero budget loads nothing.
        let mut zero_bank = ToolStateBank::open(dir.path(), 0).unwrap();
        assert_eq!(zero_bank.preload_all(false).unwrap(), 0);
        assert_eq!(zero_bank.host_cached_count(), 0);

        // Corrupted file fails preload_all when verify_checksum = true.
        let mut bytes = fs::read(&planner_path).unwrap();
        bytes[HEADER_BOUNDARY_BYTES] ^= 0xFF;
        fs::write(&planner_path, &bytes).unwrap();
        let mut corrupt_bank = ToolStateBank::open(dir.path(), one_size * 4).unwrap();
        assert!(corrupt_bank.preload_all(true).is_err());
        assert_eq!(corrupt_bank.preload_all(false).unwrap(), 3);
    }

    #[test]
    fn weights_fingerprint_defaults_to_zero_and_legacy_json_omits_it() {
        let built = make_sample_state("planner", "2.0.0", 7, 1000);
        assert_eq!(built.header().weights_fingerprint, 0);
        assert!(!built.header().to_json().contains("weights_fingerprint"));
        // Unfingerprinted legacy snapshots stay loadable by any engine build.
        assert!(built.header().validate_fingerprint(0xDEAD_BEEF).is_ok());
    }

    #[test]
    fn weights_fingerprint_roundtrips_through_disk_and_rejects_mismatch() {
        let dir = TempDir::new("fingerprint");
        let path = dir.path().join("planner_v2.0.0.q4state");
        let built =
            make_sample_state("planner", "2.0.0", 9, 2000).with_weights_fingerprint(0x1234_5678_9ABC);
        built.save_atomic(&path).unwrap();

        let loaded = FrozenToolState::load_from_file(&path, true).unwrap();
        assert_eq!(loaded.header().weights_fingerprint, 0x1234_5678_9ABC);
        assert_eq!(
            FrozenToolState::load_header_only(&path)
                .unwrap()
                .weights_fingerprint,
            0x1234_5678_9ABC
        );
        assert!(
            loaded
                .header()
                .validate_fingerprint(0x1234_5678_9ABC)
                .is_ok()
        );
        // An engine that does not enforce a fingerprint passes 0.
        assert!(loaded.header().validate_fingerprint(0).is_ok());
        match loaded.header().validate_fingerprint(0x1111) {
            Err(StateSnapshotError::FingerprintMismatch { stored, expected }) => {
                assert_eq!(stored, 0x1234_5678_9ABC);
                assert_eq!(expected, 0x1111);
            }
            other => panic!("expected FingerprintMismatch, got {other:?}"),
        }
    }

    #[test]
    fn load_rejects_snapshot_from_different_weights_fingerprint() {
        let dir = TempDir::new("fingerprint_mismatch");
        let path = dir.path().join("planner_v2.0.0.q4state");
        let fingerprint_a = 0xAAAA_0000_0000_0001;
        let fingerprint_b = 0xBBBB_0000_0000_0002;
        make_sample_state("planner", "2.0.0", 11, 4000)
            .with_weights_fingerprint(fingerprint_a)
            .save_atomic(&path)
            .unwrap();

        // Header-only discovery and full load must both refuse an engine built on weights B.
        let header = FrozenToolState::load_header_only(&path).unwrap();
        assert!(matches!(
            header.validate_fingerprint(fingerprint_b),
            Err(StateSnapshotError::FingerprintMismatch { stored, expected })
                if stored == fingerprint_a && expected == fingerprint_b
        ));
        let loaded = FrozenToolState::load_from_file(&path, true).unwrap();
        assert!(loaded.header().validate_fingerprint(fingerprint_b).is_err());
        assert!(loaded.header().validate_fingerprint(fingerprint_a).is_ok());

        // Strict validation rejects unfingerprinted (0) snapshots when engine has a fingerprint.
        let unfingerprinted = make_sample_state("planner", "2.0.0", 12, 4000);
        assert!(
            unfingerprinted
                .header()
                .validate_fingerprint_strict(fingerprint_a)
                .is_err()
        );
        assert!(
            loaded
                .header()
                .validate_fingerprint_strict(fingerprint_a)
                .is_ok()
        );
    }

    #[test]
    fn qsa_pooled_k_roundtrips_through_disk_and_bytes_with_checksum() {
        let dir = TempDir::new("qsa_pooled_k");
        let path = dir.path().join("qsa_test.q4state");
        let qsa_bytes: Vec<u8> = (0..2560usize).map(|i| (i * 13 + 7) as u8).collect();
        let built = make_sample_state("planner", "2.0.0", 16, 5000)
            .with_weights_fingerprint(0xCAFE_BABE)
            .with_qsa_pooled_k(&qsa_bytes, 16)
            .unwrap();
        assert_eq!(built.qsa_valid_len(), 16);
        assert_eq!(built.qsa_pooled_k(), qsa_bytes.as_slice());

        built.save_atomic(&path).unwrap();
        let loaded = FrozenToolState::load_from_file(&path, true).unwrap();
        assert_eq!(loaded.qsa_valid_len(), 16);
        assert_eq!(loaded.qsa_pooled_k(), qsa_bytes.as_slice());
        assert_eq!(loaded.header().weights_fingerprint, 0xCAFE_BABE);
    }

    #[test]
    fn save_or_register_in_memory_resolves_even_when_disk_save_fails() {
        let dir = TempDir::new("readonly_bank");
        // Point the bank at a path under a regular file so `create_dir_all` / write fails cleanly.
        let blocker = dir.path().join("not_a_dir");
        fs::write(&blocker, b"x").unwrap();
        let unwritable = blocker.join("sub");
        let built = make_sample_state("planner", "2.0.1", 8, 3000);
        let tokens = built.prompt_tokens().to_vec();
        let mut bank = ToolStateBank::open(&unwritable, built.host_bytes() * 4).unwrap();
        let (saved_path, save_err) = bank.save_or_register_in_memory(built);
        assert!(saved_path.is_none());
        assert!(save_err.is_some());
        let hit = bank
            .resolve_for_request(Some("planner"), Some("2.0.1"), &tokens)
            .expect("must resolve from in-memory bank even when disk write fails");
        assert_eq!(hit.header().prompt_token_len, tokens.len());
    }

    #[test]
    fn zeroize_payload_wipes_every_tensor_byte_and_prompt_token() {
        let mut state = make_sample_state("planner", "2.0.1", 0xa7, 1000);
        assert!(state.payload().iter().any(|b| *b != 0));
        let (payload_len, token_len) = (state.payload().len(), state.prompt_tokens().len());
        assert!(!state.zeroizes_on_drop(), "ordinary states keep their bytes");

        state.zeroize_payload();

        assert_eq!(state.payload().len(), payload_len, "length kept");
        assert_eq!(state.prompt_tokens().len(), token_len, "length kept");
        assert!(state.payload().iter().all(|b| *b == 0), "every tensor byte wiped");
        assert!(state.prompt_tokens().iter().all(|t| *t == 0), "every token wiped");
        assert!(state.full_k().iter().all(|b| *b == 0));
        assert!(state.ssm().iter().all(|b| *b == 0));
    }

    #[test]
    fn zeroize_on_drop_marking_survives_clone_but_not_equality() {
        let plain = make_sample_state("planner", "2.0.1", 0x11, 7);
        let protected = plain.clone().with_zeroize_on_drop();
        assert!(protected.zeroizes_on_drop());
        assert!(protected.clone().zeroizes_on_drop(), "clones of blind data also wipe");
        assert_eq!(protected, plain, "equality compares contents only");
    }

    #[test]
    fn hw_and_parallel_crc32c_match_castagnoli_vector_and_verify_q4state() {
        // Standard RFC 3720 Castagnoli CRC32C check value for "123456789".
        assert_eq!(crc32c_sw(0, b"123456789"), 0xE306_9283);
        assert_eq!(crc32c_hw(0, b"123456789"), 0xE306_9283);
        assert_eq!(crc32c_parallel(b"123456789"), 0xE306_9283);

        // Multi-megabyte payload exercises parallel P-core CRC32C + GF(2) combine.
        let mut big = vec![0u8; 3 * 1024 * 1024 + 137];
        for (i, b) in big.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(31)) ^ (i >> 7)) as u8;
        }
        let sw = crc32c_sw(0, &big);
        let hw = crc32c_hw(0, &big);
        let par = crc32c_parallel(&big);
        assert_eq!(hw, sw, "HW CRC32C must match SW Castagnoli");
        assert_eq!(par, sw, "Parallel CRC32C combine must match SW Castagnoli");

        // Verify split combine across odd boundaries.
        let a = &big[..1_000_003];
        let b = &big[1_000_003..];
        assert_eq!(crc32c_combine(crc32c_hw(0, a), crc32c_hw(0, b), b.len()), sw);

        // Newly built FrozenToolState carries payload_checksum_crc32c and validates on load.
        let state = make_sample_state("crc32c-test", "1.0.0", 0x55, 64);
        assert!(state.header().payload_checksum_crc32c.is_some());
        let dir = TempDir::new("crc32c_roundtrip");
        let path = dir.path().join("state.q4state");
        state.save_atomic(&path).unwrap();
        let loaded = FrozenToolState::load_from_file(&path, true).unwrap();
        assert_eq!(loaded, state);
    }

    #[test]
    fn ephemeral_build_with_qsa_skips_redundant_checksums_and_preserves_sections() {
        let prompt = vec![10i32, 20, 30, 40];
        let full_k = vec![1u8; 256];
        let full_v = vec![2u8; 256];
        let ssm = vec![3u8; 512];
        let conv = vec![4u8; 128];
        let ple_conv = vec![5u8; 64];
        let qsa = vec![6u8; 512];
        let input = FrozenToolStateInput {
            tool_id: "session".to_string(),
            release: "run-1".to_string(),
            prompt_tokens: &prompt,
            next_rope_pos: 4,
            kv_dtype: KvCacheDType::FP8E4M3,
            num_full_layers: 10,
            num_linear_layers: 30,
            full_k: &full_k,
            full_v: &full_v,
            mtp_k: None,
            mtp_v: None,
            mtp_last_hc: None,
            ssm: &ssm,
            conv: &conv,
            ple_conv: Some(&ple_conv),
        };
        let full = FrozenToolState::build(input.clone())
            .expect("full build")
            .with_qsa_pooled_k(&qsa, 4)
            .expect("with_qsa");
        let eph = FrozenToolState::build_ephemeral(input, Some((&qsa, 4)))
            .expect("ephemeral build");
        assert_eq!(eph.full_k(), full.full_k());
        assert_eq!(eph.full_v(), full.full_v());
        assert_eq!(eph.ssm(), full.ssm());
        assert_eq!(eph.conv(), full.conv());
        assert_eq!(eph.ple_conv(), full.ple_conv());
        assert_eq!(eph.qsa_pooled_k(), full.qsa_pooled_k());
        assert_eq!(eph.qsa_valid_len(), 4);
        assert_eq!(eph.prompt_tokens(), full.prompt_tokens());
        assert_eq!(eph.header().payload_checksum_crc32c, None);
        assert_eq!(eph.header().payload_checksum_fnv1a64, 0);
    }

}
