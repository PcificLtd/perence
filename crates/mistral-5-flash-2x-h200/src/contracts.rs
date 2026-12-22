use std::sync::Arc;

use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use zeroize::{Zeroize, Zeroizing};

use crate::model_config::{
    DEFAULT_WORKSPACE_BYTES, HIDDEN, VISION_MAX_SIZE, VISION_MERGE, VISION_PATCH,
};

pub use crate::model_config::{
    DEFAULT_MAX_VIRTUAL_SLOTS, MAX_MTP_DEPTH, MAX_SLOTS, MTP_DEPTH, ParallelMode, SlotBudget,
    VisionPlacement,
};

pub const AUTHENTICATED_TENANT_HEADER: &str = "x-perence-authenticated-tenant";
pub const VISION_PLACEHOLDER_TOKEN: u32 = 0;
pub const MAX_VISION_IMAGES: usize = 7;
pub(crate) const V15_IMG: u32 = 10;
pub(crate) const V15_IMG_BREAK: u32 = 12;
pub(crate) const V15_IMG_END: u32 = 13;

const fn default_vision_placeholder_token() -> u32 {
    VISION_PLACEHOLDER_TOKEN
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CacheTier {
    TrueZdr,
    ZdrBlindRam,
    #[default]
    Standard,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReasoningEffort {
    Low,
    Medium,
    #[default]
    High,
    Max,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RequestPriority {
    #[default]
    Interactive,
    Background,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RunIdentity {
    pub tenant: String,
    pub run_id: Option<String>,
    #[serde(default)]
    pub conversation_id: Option<String>,
    pub deletion_generation_ticket: u64,
    #[serde(default)]
    pub expected_run_sequence: Option<u64>,
    pub no_store: bool,
}

impl Zeroize for RunIdentity {
    fn zeroize(&mut self) {
        self.tenant.zeroize();
        self.run_id.zeroize();
        self.conversation_id.zeroize();
        self.deletion_generation_ticket.zeroize();
        self.expected_run_sequence.zeroize();
    }
}

impl Default for RunIdentity {
    fn default() -> Self {
        Self {
            tenant: "anonymous".into(),
            run_id: None,
            conversation_id: None,
            deletion_generation_ticket: 0,
            expected_run_sequence: None,
            no_store: false,
        }
    }
}

impl RunIdentity {
    pub fn new(tenant: impl Into<String>) -> Result<Self> {
        let identity = Self {
            tenant: tenant.into(),
            ..Self::default()
        };
        identity.validate()?;
        Ok(identity)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.tenant.is_empty() && self.tenant.len() <= 256,
            "invalid tenant length"
        );
        ensure!(
            self.tenant.trim() == self.tenant,
            "tenant must be canonical"
        );
        ensure!(
            !self.tenant.chars().any(char::is_control),
            "tenant contains control characters"
        );
        if let Some(run_id) = &self.run_id {
            ensure!(
                !run_id.is_empty() && !run_id.chars().any(char::is_control),
                "invalid run_id"
            );
        }
        if let Some(conversation_id) = &self.conversation_id {
            ensure!(
                !conversation_id.is_empty()
                    && conversation_id.len() <= 256
                    && conversation_id.trim() == conversation_id
                    && !conversation_id.chars().any(char::is_control),
                "invalid conversation_id"
            );
        }
        Ok(())
    }
}

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageInput {
    pub source: String,
    pub digest: String,
    pub width: u32,
    pub height: u32,
    pub mime: String,
    pub token_position: usize,
    pub embedding_count: usize,
    pub output_width: u32,
    pub output_height: u32,
    #[serde(default)]
    pub needs_host_decode: bool,
    #[serde(skip)]
    pub bytes: Zeroizing<Vec<u8>>,
}

impl std::fmt::Debug for ImageInput {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ImageInput")
            .field("source", &self.source)
            .field("digest", &self.digest)
            .field("width", &self.width)
            .field("height", &self.height)
            .field("mime", &self.mime)
            .field("token_position", &self.token_position)
            .field("embedding_count", &self.embedding_count)
            .field("output_width", &self.output_width)
            .field("output_height", &self.output_height)
            .field("needs_host_decode", &self.needs_host_decode)
            .field("byte_len", &self.bytes.len())
            .finish()
    }
}

pub(crate) fn decoded_image_layout(width: u32, height: u32) -> Result<(u32, usize)> {
    ensure!(width > 0 && height > 0, "invalid image dimensions");
    let stride = width
        .checked_mul(3)
        .and_then(|row| row.checked_add(64))
        .ok_or_else(|| anyhow::anyhow!("decoded image stride overflow"))?;
    let bytes = u64::from(stride) * u64::from(height);
    ensure!(
        bytes <= DEFAULT_WORKSPACE_BYTES,
        "decoded image exceeds workspace"
    );
    Ok((stride, usize::try_from(bytes)?))
}

pub(crate) fn validate_image_batch(images: &[ImageInput]) -> Result<()> {
    ensure!(
        images.len() <= MAX_VISION_IMAGES,
        "too many images in one request"
    );
    let mut remaining = usize::try_from(DEFAULT_WORKSPACE_BYTES)?;
    for image in images {
        let (_, bytes) = decoded_image_layout(image.width, image.height)?;
        remaining = remaining
            .checked_sub(bytes)
            .ok_or_else(|| anyhow::anyhow!("decoded image batch exceeds workspace"))?;
    }
    Ok(())
}

pub(crate) struct VisionPrompt {
    pub start: usize,
    pub end: usize,
    pub columns: usize,
    pub stride: usize,
}

impl ImageInput {
    pub(crate) fn prompt_layout(&self, tokens: &[u32], placeholder: u32) -> Result<VisionPrompt> {
        let framed = placeholder == V15_IMG;
        let (columns, rows) = if framed {
            let merge = VISION_PATCH * VISION_MERGE;
            (
                self.output_width as usize / merge,
                self.output_height as usize / merge,
            )
        } else {
            (self.embedding_count, 1)
        };
        ensure!(
            columns > 0 && rows > 0 && columns.checked_mul(rows) == Some(self.embedding_count),
            "invalid image prompt geometry"
        );
        let stride = columns + usize::from(framed);
        let start = self.token_position;
        let end = stride
            .checked_mul(rows)
            .and_then(|length| start.checked_add(length))
            .ok_or_else(|| anyhow::anyhow!("image prompt range overflow"))?;
        let prompt = tokens
            .get(start..end)
            .ok_or_else(|| anyhow::anyhow!("image prompt range exceeds tokens"))?;
        for (index, row) in prompt.chunks_exact(stride).enumerate() {
            ensure!(
                row[..columns].iter().all(|token| *token == placeholder),
                "image prompt range is not reserved for vision embeddings"
            );
            if framed {
                let marker = if index + 1 == rows {
                    V15_IMG_END
                } else {
                    V15_IMG_BREAK
                };
                ensure!(row[columns] == marker, "invalid image row marker");
            }
        }
        Ok(VisionPrompt {
            start,
            end,
            columns,
            stride,
        })
    }

    pub fn from_jpeg(bytes: Zeroizing<Vec<u8>>, token_position: usize) -> Result<Self> {
        let (width, height) = jpeg_dimensions(&bytes)?;
        decoded_image_layout(width, height)?;
        let (output_width, output_height, embedding_count) = vision_geometry(width, height)?;
        let digest = sha256_hex(&bytes);
        Ok(Self {
            source: format!("memory://{digest}"),
            digest,
            width,
            height,
            mime: "image/jpeg".into(),
            token_position,
            embedding_count,
            output_width,
            output_height,
            needs_host_decode: false,
            bytes,
        })
    }

    pub fn from_png(bytes: Zeroizing<Vec<u8>>, token_position: usize) -> Result<Self> {
        let (width, height) = png_dimensions(&bytes)?;
        decoded_image_layout(width, height)?;
        let (output_width, output_height, embedding_count) = vision_geometry(width, height)?;
        let digest = sha256_hex(&bytes);
        Ok(Self {
            source: format!("memory://{digest}"),
            digest,
            width,
            height,
            mime: "image/png".into(),
            token_position,
            embedding_count,
            output_width,
            output_height,
            needs_host_decode: true,
            bytes,
        })
    }

    pub fn validate(&self) -> Result<()> {
        let actual_dimensions = match self.mime.as_str() {
            "image/jpeg" => {
                ensure!(
                    !self.needs_host_decode,
                    "JPEG image unexpectedly flagged for host decode"
                );
                jpeg_dimensions(&self.bytes)?
            }
            "image/png" => {
                ensure!(
                    self.needs_host_decode,
                    "PNG image must be flagged for host decode"
                );
                png_dimensions(&self.bytes)?
            }
            other => bail!("unsupported image MIME: {other}"),
        };
        ensure!(
            self.digest.len() == 64 && self.digest.bytes().all(|byte| byte.is_ascii_hexdigit()),
            "image digest must be a full SHA-256 hex digest"
        );
        decoded_image_layout(self.width, self.height)?;
        ensure!(
            self.source == format!("memory://{}", self.digest),
            "image source must be a verified memory reference"
        );
        ensure!(
            self.digest == sha256_hex(&self.bytes),
            "image digest does not match the verified bytes"
        );
        ensure!(
            actual_dimensions == (self.width, self.height),
            "image dimensions do not match the verified bytes"
        );
        let geometry = vision_geometry(self.width, self.height)?;
        ensure!(
            geometry == (self.output_width, self.output_height, self.embedding_count),
            "image preprocessing geometry is inconsistent"
        );
        Ok(())
    }
}

pub fn vision_geometry(width: u32, height: u32) -> Result<(u32, u32, usize)> {
    ensure!(width > 0 && height > 0, "image dimensions must be nonzero");
    let merge = u32::try_from(VISION_PATCH * VISION_MERGE)?;
    let maximum = u32::try_from(VISION_MAX_SIZE)?;
    let ratio = (f64::from(width.max(height)) / f64::from(maximum)).max(1.0);
    let resize = |value: u32| {
        let scaled = (f64::from(value) / ratio).round_ties_even() as u32;
        scaled.max(1).div_ceil(merge) * merge
    };
    let output_width = resize(width);
    let output_height = resize(height);
    let embedding_count = (output_width / merge) as usize * (output_height / merge) as usize;
    Ok((output_width, output_height, embedding_count))
}

#[derive(Clone)]
pub struct VisionPatchBatch {
    pub output_width: u32,
    pub output_height: u32,
    pub values: Zeroizing<Vec<u16>>,
    pub positions: Zeroizing<Vec<u32>>,
}

impl VisionPatchBatch {
    pub fn new(output_width: u32, output_height: u32, values: Zeroizing<Vec<u16>>) -> Result<Self> {
        let patch = u32::try_from(VISION_PATCH)?;
        ensure!(
            output_width > 0
                && output_height > 0
                && output_width.is_multiple_of(patch)
                && output_height.is_multiple_of(patch),
            "invalid vision patch geometry"
        );
        let grid_width = output_width / patch;
        let grid_height = output_height / patch;
        let merge = u32::try_from(VISION_MERGE)?;
        ensure!(
            grid_width.is_multiple_of(merge) && grid_height.is_multiple_of(merge),
            "vision patch grid is not divisible by the spatial merge"
        );
        let patch_count = grid_width as usize * grid_height as usize;
        let expected = patch_count * VISION_PATCH * VISION_PATCH * 3;
        ensure!(
            values.len() == expected,
            "vision patch payload length mismatch"
        );
        let mut positions = Zeroizing::new(Vec::with_capacity(patch_count * 2));
        for row in 0..grid_height {
            for column in 0..grid_width {
                positions.push(row);
                positions.push(column);
            }
        }
        Ok(Self {
            output_width,
            output_height,
            values,
            positions,
        })
    }

    pub fn embedding_count(&self) -> usize {
        let merge = u32::try_from(VISION_MERGE).expect("vision merge fits u32");
        let patch = u32::try_from(VISION_PATCH).expect("vision patch fits u32");
        (self.output_width / (patch * merge)) as usize
            * (self.output_height / (patch * merge)) as usize
    }
}

#[derive(Clone)]
pub struct VisionEmbeddingOverride {
    pub token_position: usize,
    pub values: Zeroizing<Vec<u16>>,
}

impl VisionEmbeddingOverride {
    pub fn new(token_position: usize, values: Zeroizing<Vec<u16>>) -> Result<Self> {
        ensure!(
            !values.is_empty() && values.len().is_multiple_of(HIDDEN),
            "invalid vision embedding override length"
        );
        Ok(Self {
            token_position,
            values,
        })
    }

    pub fn embedding_count(&self) -> usize {
        self.values.len() / HIDDEN
    }
}

pub fn vision_prefix_identity(images: &[ImageInput]) -> Result<([u8; 32], Vec<u32>)> {
    if images.is_empty() {
        return Ok(([0; 32], Vec::new()));
    }
    let mut hasher = Sha256::new();
    let mut positions = Vec::new();
    for image in images {
        image.validate()?;
        let digest = parse_digest(&image.digest)?;
        let token_position = u32::try_from(image.token_position)?;
        let grid_width = image.output_width / u32::try_from(VISION_PATCH)?;
        let grid_height = image.output_height / u32::try_from(VISION_PATCH)?;
        hasher.update(digest);
        hasher.update(token_position.to_le_bytes());
        hasher.update(image.output_width.to_le_bytes());
        hasher.update(image.output_height.to_le_bytes());
        positions.push(token_position);
        positions.push(grid_width);
        positions.push(grid_height);
        for row in 0..grid_height {
            for column in 0..grid_width {
                positions.push(row);
                positions.push(column);
                hasher.update(row.to_le_bytes());
                hasher.update(column.to_le_bytes());
            }
        }
    }
    Ok((hasher.finalize().into(), positions))
}

fn parse_digest(value: &str) -> Result<[u8; 32]> {
    ensure!(value.len() == 64, "invalid digest length");
    let mut digest = [0u8; 32];
    for (index, byte) in digest.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&value[index * 2..index * 2 + 2], 16)?;
    }
    Ok(digest)
}

pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn jpeg_dimensions(bytes: &[u8]) -> Result<(u32, u32)> {
    ensure!(
        bytes.len() >= 4 && bytes[..2] == [0xff, 0xd8],
        "invalid JPEG"
    );
    let mut offset = 2usize;
    while offset + 4 <= bytes.len() {
        if bytes[offset] != 0xff {
            offset += 1;
            continue;
        }
        let marker = bytes[offset + 1];
        offset += 2;
        if marker == 0x01 || (0xd0..=0xd9).contains(&marker) {
            continue;
        }
        ensure!(offset + 2 <= bytes.len(), "truncated JPEG segment");
        let length = usize::from(u16::from_be_bytes([bytes[offset], bytes[offset + 1]]));
        ensure!(
            length >= 2 && offset + length <= bytes.len(),
            "invalid JPEG segment"
        );
        if matches!(
            marker,
            0xc0 | 0xc1
                | 0xc2
                | 0xc3
                | 0xc5
                | 0xc6
                | 0xc7
                | 0xc9
                | 0xca
                | 0xcb
                | 0xcd
                | 0xce
                | 0xcf
        ) {
            ensure!(length >= 7, "invalid JPEG frame");
            let height = u32::from(u16::from_be_bytes([bytes[offset + 3], bytes[offset + 4]]));
            let width = u32::from(u16::from_be_bytes([bytes[offset + 5], bytes[offset + 6]]));
            return Ok((width, height));
        }
        offset += length;
    }
    bail!("JPEG dimensions not found")
}

fn png_dimensions(bytes: &[u8]) -> Result<(u32, u32)> {
    const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
    ensure!(bytes.len() >= 33 && bytes[..8] == SIGNATURE, "invalid PNG");
    let chunk_len = u32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    ensure!(
        chunk_len == 13 && &bytes[12..16] == b"IHDR",
        "invalid PNG IHDR chunk"
    );
    let width = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let height = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    ensure!(width > 0 && height > 0, "invalid PNG dimensions");
    Ok((width, height))
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RequestSpec {
    pub request_id: String,
    pub token_ids: Vec<u32>,
    pub images: Vec<ImageInput>,
    #[serde(default = "default_vision_placeholder_token")]
    pub vision_placeholder_token: u32,
    pub max_new_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    #[serde(default)]
    pub seed: Option<u64>,
    pub reasoning_effort: ReasoningEffort,
    pub cache_tier: CacheTier,
    pub run_identity: RunIdentity,
    pub json_schema: Option<serde_json::Value>,
    pub stop_sequences: Vec<String>,
    pub priority: RequestPriority,
    pub is_final_turn: bool,
    pub allow_prefix_pin: bool,
    pub cache_read_only: bool,
    pub mtp_depth: u8,
}

pub(crate) fn reserve_sensitive<T: Copy + Zeroize>(target: &mut Vec<T>, additional: usize) {
    let needed = target.len().saturating_add(additional);
    if target.capacity() < needed {
        let capacity = needed.max(target.capacity().saturating_mul(2)).max(8);
        let mut replacement = Vec::with_capacity(capacity);
        replacement.extend_from_slice(target);
        target.zeroize();
        *target = replacement;
    }
}

pub(crate) fn extend_sensitive<T: Copy + Zeroize>(target: &mut Vec<T>, data: &[T]) {
    reserve_sensitive(target, data.len());
    target.extend_from_slice(data);
}

pub(crate) fn push_sensitive(target: &mut String, text: &str) {
    let needed = target.len().saturating_add(text.len());
    if target.capacity() < needed {
        let capacity = needed.max(target.capacity().saturating_mul(2)).max(8);
        let mut replacement = String::with_capacity(capacity);
        replacement.push_str(target);
        target.zeroize();
        *target = replacement;
    }
    target.push_str(text);
}

pub(crate) fn scrub_json(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::String(text) => text.zeroize(),
        serde_json::Value::Array(items) => items.iter_mut().for_each(scrub_json),
        serde_json::Value::Object(fields) => {
            for (mut key, mut item) in std::mem::take(fields) {
                key.zeroize();
                scrub_json(&mut item);
            }
        }
        _ => {}
    }
}

impl Zeroize for RequestSpec {
    fn zeroize(&mut self) {
        self.token_ids.zeroize();
        self.request_id.zeroize();
        self.stop_sequences.zeroize();
        self.seed.zeroize();
        self.run_identity.zeroize();
        for image in &mut self.images {
            image.source.zeroize();
            image.digest.zeroize();
        }
        self.images.clear();
        if let Some(mut schema) = self.json_schema.take() {
            scrub_json(&mut schema);
        }
    }
}

impl RequestSpec {
    pub fn new(request_id: impl Into<String>, token_ids: Vec<u32>) -> Self {
        Self {
            request_id: request_id.into(),
            token_ids,
            images: Vec::new(),
            vision_placeholder_token: VISION_PLACEHOLDER_TOKEN,
            max_new_tokens: 1_024,
            temperature: 1.0,
            top_p: 1.0,
            min_p: 0.005,
            seed: None,
            reasoning_effort: ReasoningEffort::High,
            cache_tier: CacheTier::Standard,
            run_identity: RunIdentity::default(),
            json_schema: None,
            stop_sequences: Vec::new(),
            priority: RequestPriority::Interactive,
            is_final_turn: true,
            allow_prefix_pin: false,
            cache_read_only: false,
            mtp_depth: MTP_DEPTH,
        }
    }

    pub fn validate(&self) -> Result<()> {
        self.validate_with_vision_token(self.vision_placeholder_token)
    }

    pub fn validate_with_vision_token(&self, vision_token: u32) -> Result<()> {
        ensure!(!self.request_id.is_empty(), "request_id cannot be empty");
        ensure!(self.max_new_tokens > 0, "max_new_tokens must be nonzero");
        ensure!(
            self.temperature.is_finite() && self.temperature >= 0.0,
            "invalid temperature"
        );
        ensure!(
            self.top_p.is_finite() && (0.0..=1.0).contains(&self.top_p) && self.top_p > 0.0,
            "invalid top_p"
        );
        ensure!(
            self.min_p.is_finite() && (0.0..=1.0).contains(&self.min_p),
            "invalid min_p"
        );
        ensure!(
            self.mtp_depth <= MAX_MTP_DEPTH,
            "mtp_depth exceeds MAX_MTP_DEPTH"
        );
        ensure!(
            self.stop_sequences
                .iter()
                .all(|sequence| !sequence.is_empty()),
            "empty stop sequence"
        );
        if let Some(schema) = &self.json_schema {
            ensure!(
                schema.is_object() || schema.is_boolean(),
                "JSON schema must be an object or boolean"
            );
        }
        self.run_identity.validate()?;
        validate_image_batch(&self.images)?;
        let mut next_position = 0usize;
        for image in &self.images {
            image.validate()?;
            ensure!(
                image.token_position >= next_position,
                "image prompt positions overlap or are out of order"
            );
            next_position = image.prompt_layout(&self.token_ids, vision_token)?.end;
        }
        if self.cache_tier == CacheTier::TrueZdr && !self.run_identity.no_store {
            bail!("TrueZdr requires a no-store run identity");
        }
        if self.run_identity.no_store && self.cache_tier == CacheTier::Standard {
            bail!("no-store requests require a ZDR cache tier");
        }
        if self.run_identity.no_store && self.allow_prefix_pin {
            bail!("no-store requests cannot allow prefix pinning");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SamplingRequest {
    pub retire_draft: bool,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u64,
    pub step: u64,
    pub greedy: bool,
    pub mask: Option<crate::grammar::GrammarMask>,
}

impl SamplingRequest {
    pub fn new(request: &RequestSpec) -> Result<Self> {
        request.validate()?;
        let greedy = request.temperature == 0.0;
        let seed = match request.seed {
            Some(seed) => seed,
            None if !greedy => {
                let mut bytes = [0u8; 8];
                getrandom::getrandom(&mut bytes)
                    .map_err(|_| anyhow::anyhow!("operating system randomness unavailable"))?;
                u64::from_le_bytes(bytes)
            }
            None => 0,
        };
        Ok(Self {
            retire_draft: false,
            temperature: request.temperature,
            top_p: request.top_p,
            min_p: request.min_p,
            seed,
            step: 0,
            greedy,
            mask: None,
        })
    }

    pub fn next(&self, mask: Option<crate::grammar::GrammarMask>) -> Self {
        Self {
            step: self.step.wrapping_add(1),
            mask,
            ..self.clone()
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BootTemperature {
    #[default]
    Cold,
    Warm,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadBackendStats {
    pub bytes_read: u64,
    pub direct_bytes: u64,
    pub buffered_bytes: u64,
    pub buffered_fallbacks: u64,
}

impl ReadBackendStats {
    pub(crate) fn delta(self, initial: Self) -> Self {
        Self {
            bytes_read: self.bytes_read.saturating_sub(initial.bytes_read),
            direct_bytes: self.direct_bytes.saturating_sub(initial.direct_bytes),
            buffered_bytes: self.buffered_bytes.saturating_sub(initial.buffered_bytes),
            buffered_fallbacks: self
                .buffered_fallbacks
                .saturating_sub(initial.buffered_fallbacks),
        }
    }
}

impl std::ops::AddAssign for ReadBackendStats {
    fn add_assign(&mut self, other: Self) {
        self.bytes_read = self.bytes_read.saturating_add(other.bytes_read);
        self.direct_bytes = self.direct_bytes.saturating_add(other.direct_bytes);
        self.buffered_bytes = self.buffered_bytes.saturating_add(other.buffered_bytes);
        self.buffered_fallbacks = self
            .buffered_fallbacks
            .saturating_add(other.buffered_fallbacks);
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BootTimingReport {
    pub manifest_ms: f64,
    pub alloc_ms: f64,
    pub core_read_ms: f64,
    pub core_h2d_ms: f64,
    pub text_ready_ms: Option<f64>,
    pub mtp_ready_ms: Option<f64>,
    pub vision_ready_ms: Option<f64>,
    pub total_ready_ms: f64,
    #[serde(default)]
    pub io: ReadBackendStats,
    pub bytes_read_disk: u64,
    pub bytes_h2d: u64,
    pub cold_or_warm: BootTemperature,
    pub used_keeper: bool,
    pub used_gds: bool,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenUsage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
    pub reasoning_tokens: u64,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FinishReason {
    #[default]
    Stop,
    Length,
    ToolCall,
    ContentFilter,
    Error,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum TokenEvent {
    Token {
        token_id: u32,
        text: String,
        logprob: Option<f32>,
    },
    ReasoningToken {
        token_id: u32,
        text: String,
    },
    ToolCallDelta {
        call_id: String,
        arguments_delta: String,
    },
    Done {
        finish_reason: FinishReason,
        usage: TokenUsage,
        cached_tokens: u64,
        cache_hit_ratio: f32,
        ttft_ms: Option<f64>,
        itl_ms: Option<f64>,
    },
    Error {
        message: String,
        retryable: bool,
    },
}

impl Zeroize for TokenEvent {
    fn zeroize(&mut self) {
        match self {
            Self::Token {
                token_id,
                text,
                logprob,
            } => {
                token_id.zeroize();
                text.zeroize();
                logprob.zeroize();
            }
            Self::ReasoningToken { token_id, text } => {
                token_id.zeroize();
                text.zeroize();
            }
            Self::ToolCallDelta {
                call_id,
                arguments_delta,
            } => {
                call_id.zeroize();
                arguments_delta.zeroize();
            }
            Self::Error { message, .. } => message.zeroize(),
            Self::Done { .. } => {}
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ProgressiveReadyState {
    #[default]
    LoadingCore,
    TextReady,
    TextAndMtpReady,
    FullyReady,
}

impl ProgressiveReadyState {
    pub const fn allows_text(self) -> bool {
        matches!(
            self,
            Self::TextReady | Self::TextAndMtpReady | Self::FullyReady
        )
    }

    pub const fn allows_mtp(self) -> bool {
        matches!(self, Self::TextAndMtpReady | Self::FullyReady)
    }

    pub const fn allows_vision(self) -> bool {
        matches!(self, Self::FullyReady)
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PageId(pub u64);

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct KvPageHandle {
    pub page_id: PageId,
    pub rank: u32,
    pub generation: u64,
}

#[derive(Debug, Clone)]
pub struct KvPageWindow {
    table: Arc<[KvPageHandle]>,
    ids: Arc<[u64]>,
    count: usize,
}

impl KvPageWindow {
    pub fn new(table: &Arc<[KvPageHandle]>, count: usize) -> Result<Self> {
        ensure!(
            (1..=table.len()).contains(&count),
            "invalid KV page window length {count} for {} pages",
            table.len()
        );
        let first = table[0];
        ensure!(
            table
                .iter()
                .all(|page| page.rank == first.rank && page.generation == first.generation),
            "mixed rank or generation in KV page table"
        );
        Ok(Self {
            table: Arc::clone(table),
            ids: table.iter().map(|page| page.page_id.0).collect(),
            count,
        })
    }

    pub fn prefix(&self, count: usize) -> Result<Self> {
        ensure!(
            (1..=self.count).contains(&count),
            "invalid KV prefix length {count} for {} pages",
            self.count
        );
        Ok(Self {
            count,
            ..self.clone()
        })
    }

    pub fn ids_for(&self, slot: GdpSlotHandle) -> Result<&[u64]> {
        let first = self.table[0];
        ensure!(
            first.rank == slot.rank && first.generation == slot.generation,
            "page rank or generation mismatch"
        );
        Ok(&self.ids[..self.count])
    }

    pub(crate) fn from_slice(pages: &[KvPageHandle]) -> Result<Self> {
        Self::new(&Arc::from(pages), pages.len())
    }

    pub(crate) fn for_rank(&self, rank: u32) -> Self {
        Self {
            table: self
                .table
                .iter()
                .map(|page| KvPageHandle { rank, ..*page })
                .collect(),
            ids: Arc::clone(&self.ids),
            count: self.count,
        }
    }
}

impl std::ops::Deref for KvPageWindow {
    type Target = [KvPageHandle];

    fn deref(&self) -> &Self::Target {
        self.as_ref()
    }
}

impl AsRef<[KvPageHandle]> for KvPageWindow {
    fn as_ref(&self) -> &[KvPageHandle] {
        &self.table[..self.count]
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GdpSlotHandle {
    pub slot: u32,
    pub rank: u32,
    pub generation: u64,
}

#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub struct DcpPartial {
    pub rank: u32,
    pub topk_indices: Vec<u32>,
    pub topk_scores: Vec<f32>,
    pub log_sum_exp: f32,
}

impl Drop for DcpPartial {
    fn drop(&mut self) {
        self.topk_indices.zeroize();
        self.topk_scores.zeroize();
        self.log_sum_exp.zeroize();
    }
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceInfo {
    pub name: String,
    pub compute_capability: (u32, u32),
    pub total_memory_bytes: u64,
    pub free_memory_bytes: u64,
    pub sm_count: u32,
    pub nvlink_peer: bool,
    pub persisting_l2_max: u64,
    pub green_ctx_sm_granularity: u32,
    pub nvlink_peer_access: bool,
    pub nvlink_multicast_capable: bool,
    pub nvml_power_mw: Option<u32>,
    pub jpeg_engine_count: u32,
    pub physical_l2_bytes: u64,
    pub access_policy_max_window_bytes: u64,
    pub persisting_l2_limit_bytes: u64,
    pub access_policy_window_bytes: u64,
}

mod arc_rank_bytes {
    use std::sync::Arc;

    use serde::{Deserialize, Deserializer, Serialize, Serializer, de};

    use super::{PhysicalCheckpoint, RankSnapshot, SharedRankSnapshot, reserve_sensitive};

    pub fn serialize<S>(ranks: &[SharedRankSnapshot; 2], serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        [ranks[0].as_slice(), ranks[1].as_slice()].serialize(serializer)
    }

    impl<'de> Deserialize<'de> for RankSnapshot {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            struct Bytes;

            impl<'de> de::Visitor<'de> for Bytes {
                type Value = RankSnapshot;

                fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                    f.write_str("a sequence of checkpoint bytes")
                }

                fn visit_seq<A: de::SeqAccess<'de>>(
                    self,
                    mut seq: A,
                ) -> Result<RankSnapshot, A::Error> {
                    let mut rank = RankSnapshot(Vec::with_capacity(
                        seq.size_hint().unwrap_or(0).min(1 << 20),
                    ));
                    while let Some(byte) = seq.next_element()? {
                        reserve_sensitive(&mut rank.0, 1);
                        rank.0.push(byte);
                    }
                    Ok(rank)
                }
            }

            deserializer.deserialize_seq(Bytes)
        }
    }

    impl<'de> Deserialize<'de> for PhysicalCheckpoint {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            #[derive(Deserialize)]
            #[serde(rename = "PhysicalCheckpoint")]
            struct Checkpoint {
                format: u32,
                position: u64,
                logits_pending: bool,
                ranks: [RankSnapshot; 2],
            }

            let data = Checkpoint::deserialize(deserializer)?;
            Ok(Self {
                format: data.format,
                position: data.position,
                logits_pending: data.logits_pending,
                ranks: data.ranks.map(Arc::new),
            })
        }
    }
}

#[derive(Clone, PartialEq, Eq)]
pub struct RankSnapshot(pub(crate) Vec<u8>);

impl RankSnapshot {
    pub fn as_slice(&self) -> &[u8] {
        &self.0
    }
}

impl std::ops::Deref for RankSnapshot {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for RankSnapshot {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Zeroize for RankSnapshot {
    fn zeroize(&mut self) {
        self.0.as_mut_slice().zeroize();
        self.0.spare_capacity_mut().zeroize();
    }
}

impl Drop for RankSnapshot {
    fn drop(&mut self) {
        self.zeroize();
    }
}

pub type SharedRankSnapshot = Arc<RankSnapshot>;

#[derive(Clone, PartialEq, Eq, Serialize)]
pub struct PhysicalCheckpoint {
    pub format: u32,
    pub position: u64,
    pub logits_pending: bool,
    #[serde(with = "arc_rank_bytes")]
    pub ranks: [SharedRankSnapshot; 2],
}

impl PhysicalCheckpoint {
    pub fn new(position: u64, logits_pending: bool, ranks: [Vec<u8>; 2]) -> Self {
        Self::new_shared(
            position,
            logits_pending,
            ranks.map(|rank| Arc::new(RankSnapshot(rank))),
        )
    }

    pub fn new_shared(position: u64, logits_pending: bool, ranks: [SharedRankSnapshot; 2]) -> Self {
        Self {
            format: 1,
            position,
            logits_pending,
            ranks,
        }
    }
}

impl std::fmt::Debug for PhysicalCheckpoint {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PhysicalCheckpoint")
            .field("format", &self.format)
            .field("position", &self.position)
            .field("logits_pending", &self.logits_pending)
            .field("rank_bytes", &self.ranks.each_ref().map(|rank| rank.len()))
            .finish()
    }
}

pub struct PrefillSequence {
    pub slots: [GdpSlotHandle; 2],
    pub pages: [KvPageWindow; 2],
    pub tokens: Zeroizing<Vec<u32>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillBatchLimits {
    pub max_rows: usize,
    pub expert_threshold: usize,
}

impl PrefillBatchLimits {
    pub fn compatible(&self, first: usize, other: usize) -> bool {
        (16..=self.max_rows).contains(&first)
            && (16..=self.max_rows).contains(&other)
            && (first >= self.expert_threshold) == (other >= self.expert_threshold)
    }

    pub fn validate(&self, prompts: &[PrefillSequence]) -> Result<()> {
        ensure!(
            (2..=MAX_SLOTS as usize).contains(&prompts.len()),
            "invalid prefill batch size"
        );
        let mut used = 0u128;
        let mut remaining = self.max_rows.min(256);
        for prompt in prompts {
            let len = prompt.tokens.len();
            ensure!(
                len <= remaining && self.compatible(prompts[0].tokens.len(), len),
                "incompatible prefill lengths"
            );
            remaining -= len;
            let [left, right] = prompt.slots;
            ensure!(
                left.rank == 0
                    && right.rank == 1
                    && left.slot == right.slot
                    && left.generation != 0
                    && left.generation == right.generation,
                "prefill slot mismatch"
            );
            ensure!(
                u64::from(left.slot) < MAX_SLOTS && used & (1u128 << left.slot) == 0,
                "duplicate or invalid prefill slot"
            );
            used |= 1u128 << left.slot;
            let ids = prompt.pages[0].ids_for(left)?;
            ensure!(
                ids.len() == len.div_ceil(crate::model_config::PAGE_TOKENS as usize)
                    && ids == prompt.pages[1].ids_for(right)?,
                "prefill page mismatch"
            );
            ensure!(
                prompt
                    .tokens
                    .iter()
                    .all(|&id| (id as usize) < crate::model_config::VOCAB),
                "prefill token outside vocabulary"
            );
        }
        Ok(())
    }
}

pub trait ForwardBackend: Send {
    fn prefill_batch_limits(&self) -> Option<PrefillBatchLimits> {
        None
    }

    fn prefill_batch_ranks(&mut self, _prompts: Arc<[PrefillSequence]>) -> Result<()> {
        bail!("backend does not support grouped prefill")
    }

    fn prefill_chunk(
        &mut self,
        slot: GdpSlotHandle,
        pages: &[KvPageHandle],
        tokens: &[u32],
    ) -> Result<()>;
    fn advance_token(&mut self, slot: GdpSlotHandle, page: KvPageHandle, token: u32) -> Result<()>;
    fn sample_current_logits(&mut self, slot: GdpSlotHandle) -> Result<TokenEvent>;
    fn sample_current_logits_with(
        &mut self,
        slot: GdpSlotHandle,
        request: &SamplingRequest,
    ) -> Result<TokenEvent> {
        if request.greedy && request.mask.is_none() {
            self.sample_current_logits(slot)
        } else {
            let _ = slot;
            bail!("backend does not support sampling configuration or grammar masks")
        }
    }
    fn sample_current_partial(&mut self, slot: GdpSlotHandle) -> Result<DcpPartial> {
        let _ = slot;
        bail!("backend does not expose unsampled partial logits")
    }
    fn sample_current_partial_with(
        &mut self,
        slot: GdpSlotHandle,
        request: &SamplingRequest,
    ) -> Result<DcpPartial> {
        if request.greedy && request.mask.is_none() {
            self.sample_current_partial(slot)
        } else {
            let _ = slot;
            bail!("backend does not support partial sampling configuration or grammar masks")
        }
    }
    fn prefill_ranks(
        &mut self,
        slots: [GdpSlotHandle; 2],
        pages: [&[KvPageHandle]; 2],
        tokens: &[u32],
    ) -> Result<()> {
        self.prefill_chunk(slots[0], pages[0], tokens)?;
        self.prefill_chunk(slots[1], pages[1], tokens)
    }
    fn prefill_ranks_with_overrides(
        &mut self,
        slots: [GdpSlotHandle; 2],
        pages: [&[KvPageHandle]; 2],
        tokens: &[u32],
        overrides: &[VisionEmbeddingOverride],
    ) -> Result<()> {
        if overrides.is_empty() {
            self.prefill_ranks(slots, pages, tokens)
        } else {
            let _ = (slots, pages, tokens, overrides);
            bail!("backend does not support vision embedding overrides")
        }
    }
    fn prefill_ranks_with_overrides_logits(
        &mut self,
        slots: [GdpSlotHandle; 2],
        pages: [&[KvPageHandle]; 2],
        tokens: &[u32],
        overrides: &[VisionEmbeddingOverride],
        emit_logits: bool,
    ) -> Result<()> {
        let _ = emit_logits;
        self.prefill_ranks_with_overrides(slots, pages, tokens, overrides)
    }
    fn prefill_ranks_shared(
        &mut self,
        slots: [GdpSlotHandle; 2],
        pages: [KvPageWindow; 2],
        tokens: &[u32],
        overrides: Vec<VisionEmbeddingOverride>,
        emit_logits: bool,
    ) -> Result<()> {
        self.prefill_ranks_with_overrides_logits(
            slots,
            [pages[0].as_ref(), pages[1].as_ref()],
            tokens,
            &overrides,
            emit_logits,
        )
    }
    fn prepare_vision(&mut self, images: Vec<ImageInput>) -> Result<Vec<VisionPatchBatch>> {
        let _ = images;
        bail!("backend does not support native vision preprocessing")
    }
    fn vision_encode_ranks(
        &mut self,
        patches: &VisionPatchBatch,
    ) -> Result<[Zeroizing<Vec<u16>>; 2]> {
        let _ = patches;
        bail!("backend does not support paired vision encoding")
    }
    fn scrub_vision_ranks(&mut self) -> Result<()> {
        Ok(())
    }
    fn supports_draft_restart(&self) -> bool {
        false
    }
    fn advance_with_draft_ranks(
        &mut self,
        _slots: [GdpSlotHandle; 2],
        _pages: [KvPageHandle; 2],
        _token: u32,
    ) -> Result<()> {
        bail!("backend does not support draft restart")
    }
    fn advance_ranks(
        &mut self,
        slots: [GdpSlotHandle; 2],
        pages: [KvPageHandle; 2],
        token: u32,
    ) -> Result<()> {
        self.advance_token(slots[0], pages[0], token)?;
        self.advance_token(slots[1], pages[1], token)
    }
    fn sample_current_ranks(&mut self, slots: [GdpSlotHandle; 2]) -> Result<[TokenEvent; 2]> {
        Ok([
            self.sample_current_logits(slots[0])?,
            self.sample_current_logits(slots[1])?,
        ])
    }
    fn sample_current_ranks_with(
        &mut self,
        slots: [GdpSlotHandle; 2],
        request: &SamplingRequest,
    ) -> Result<[TokenEvent; 2]> {
        Ok([
            self.sample_current_logits_with(slots[0], request)?,
            self.sample_current_logits_with(slots[1], request)?,
        ])
    }
    fn sample_current_partial_ranks(
        &mut self,
        slots: [GdpSlotHandle; 2],
    ) -> Result<[DcpPartial; 2]> {
        Ok([
            self.sample_current_partial(slots[0])?,
            self.sample_current_partial(slots[1])?,
        ])
    }
    fn sample_current_partial_ranks_with(
        &mut self,
        slots: [GdpSlotHandle; 2],
        request: &SamplingRequest,
    ) -> Result<[DcpPartial; 2]> {
        Ok([
            self.sample_current_partial_with(slots[0], request)?,
            self.sample_current_partial_with(slots[1], request)?,
        ])
    }
    fn decode_step(
        &mut self,
        slot: GdpSlotHandle,
        page: KvPageHandle,
        token: u32,
    ) -> Result<TokenEvent> {
        self.advance_token(slot, page, token)?;
        self.sample_current_logits(slot)
    }
    fn decode_partial(
        &mut self,
        slot: GdpSlotHandle,
        page: KvPageHandle,
        token: u32,
    ) -> Result<DcpPartial> {
        self.advance_token(slot, page, token)?;
        self.sample_current_partial(slot)
    }
    fn supports_per_token_draft_masks(&self) -> bool {
        false
    }
    fn supports_configured_mtp(&self) -> bool {
        false
    }
    fn mtp_draft_and_verify(
        &mut self,
        slot: GdpSlotHandle,
        pages: &[KvPageHandle],
        depth: u8,
    ) -> Result<Vec<TokenEvent>>;
    fn mtp_draft_and_verify_with(
        &mut self,
        slot: GdpSlotHandle,
        pages: &[KvPageHandle],
        depth: u8,
        request: &SamplingRequest,
    ) -> Result<Vec<TokenEvent>> {
        if request.greedy && request.mask.is_none() {
            self.mtp_draft_and_verify(slot, pages, depth)
        } else {
            let _ = (slot, pages, depth);
            bail!("backend does not support MTP sampling configuration or grammar masks")
        }
    }
    fn mtp_draft_and_verify_ranks(
        &mut self,
        slots: [GdpSlotHandle; 2],
        pages: [&[KvPageHandle]; 2],
        depth: u8,
    ) -> Result<[Vec<TokenEvent>; 2]> {
        Ok([
            self.mtp_draft_and_verify(slots[0], pages[0], depth)?,
            self.mtp_draft_and_verify(slots[1], pages[1], depth)?,
        ])
    }
    fn mtp_draft_and_verify_ranks_with(
        &mut self,
        slots: [GdpSlotHandle; 2],
        pages: [&[KvPageHandle]; 2],
        depth: u8,
        request: &SamplingRequest,
    ) -> Result<[Vec<TokenEvent>; 2]> {
        Ok([
            self.mtp_draft_and_verify_with(slots[0], pages[0], depth, request)?,
            self.mtp_draft_and_verify_with(slots[1], pages[1], depth, request)?,
        ])
    }
    fn mtp_draft_and_verify_ranks_shared(
        &mut self,
        slots: [GdpSlotHandle; 2],
        pages: [&Arc<[KvPageHandle]>; 2],
        page_len: usize,
        depth: u8,
        request: &SamplingRequest,
    ) -> Result<[Vec<TokenEvent>; 2]> {
        ensure!(
            page_len > 0 && pages.iter().all(|table| page_len <= table.len()),
            "invalid shared MTP page window"
        );
        self.mtp_draft_and_verify_ranks_with(
            slots,
            [&pages[0][..page_len], &pages[1][..page_len]],
            depth,
            request,
        )
    }
    fn mtp_ranks_windows(
        &mut self,
        slots: [GdpSlotHandle; 2],
        windows: [KvPageWindow; 2],
        depth: u8,
        request: &SamplingRequest,
    ) -> Result<[Vec<TokenEvent>; 2]> {
        ensure!(windows[0].len() == windows[1].len(), "unequal MTP windows");
        self.mtp_draft_and_verify_ranks_shared(
            slots,
            [&windows[0].table, &windows[1].table],
            windows[0].len(),
            depth,
            request,
        )
    }
    fn dcp2_combine(&mut self, partials: &[DcpPartial]) -> Result<DcpPartial>;
    fn dcp2_combine_with(
        &mut self,
        slot: GdpSlotHandle,
        partials: &[DcpPartial],
        request: &SamplingRequest,
    ) -> Result<DcpPartial> {
        if request.greedy && request.mask.is_none() {
            self.dcp2_combine(partials)
        } else {
            let _ = (slot, partials);
            bail!("backend does not support DCP sampling configuration or grammar masks")
        }
    }
    fn dcp2_combine_ranks(
        &mut self,
        slots: [GdpSlotHandle; 2],
        partials: &[DcpPartial],
    ) -> Result<DcpPartial> {
        let _ = slots;
        self.dcp2_combine(partials)
    }
    fn dcp2_combine_ranks_with(
        &mut self,
        slots: [GdpSlotHandle; 2],
        partials: &[DcpPartial],
        request: &SamplingRequest,
    ) -> Result<DcpPartial> {
        self.dcp2_combine_with(slots[0], partials, request)
    }
    fn snapshot_state(&self, slot: GdpSlotHandle) -> Result<Vec<u8>> {
        let _ = slot;
        bail!("physical backend snapshot is unsupported")
    }
    fn restore_state(
        &mut self,
        slot: GdpSlotHandle,
        pages: &[KvPageHandle],
        snapshot: &[u8],
    ) -> Result<()> {
        let _ = (slot, pages, snapshot);
        bail!("physical backend restore is unsupported")
    }
    fn verify_state(
        &self,
        slot: GdpSlotHandle,
        pages: &[KvPageHandle],
        snapshot: &[u8],
    ) -> Result<()> {
        let _ = (slot, pages, snapshot);
        bail!("physical backend readback verification is unsupported")
    }
    fn checkpoint_ranks(
        &mut self,
        slots: [GdpSlotHandle; 2],
        position: u64,
        logits_pending: bool,
    ) -> Result<PhysicalCheckpoint> {
        Ok(PhysicalCheckpoint::new(
            position,
            logits_pending,
            self.snapshot_ranks(slots)?,
        ))
    }
    fn snapshot_ranks(&mut self, slots: [GdpSlotHandle; 2]) -> Result<[Vec<u8>; 2]> {
        let first = self.snapshot_state(slots[0]);
        let second = self.snapshot_state(slots[1]);
        match (first, second) {
            (Ok(first), Ok(second)) => Ok([first, second]),
            (Err(error), Ok(mut output)) => {
                output.zeroize();
                Err(anyhow::anyhow!("rank 0 snapshot failed: {error:#}"))
            }
            (Ok(mut output), Err(error)) => {
                output.zeroize();
                Err(anyhow::anyhow!("rank 1 snapshot failed: {error:#}"))
            }
            (Err(first), Err(second)) => Err(anyhow::anyhow!(
                "rank 0 snapshot failed: {first:#}; rank 1 snapshot failed: {second:#}"
            )),
        }
    }
    fn restore_ranks(
        &mut self,
        slots: [GdpSlotHandle; 2],
        pages: [&[KvPageHandle]; 2],
        snapshots: &[Vec<u8>; 2],
    ) -> Result<()> {
        let first = self.restore_state(slots[0], pages[0], &snapshots[0]);
        let second = self.restore_state(slots[1], pages[1], &snapshots[1]);
        match (first, second) {
            (Ok(()), Ok(())) => Ok(()),
            (Err(error), Ok(())) => Err(anyhow::anyhow!("rank 0 restore failed: {error:#}")),
            (Ok(()), Err(error)) => Err(anyhow::anyhow!("rank 1 restore failed: {error:#}")),
            (Err(first), Err(second)) => Err(anyhow::anyhow!(
                "rank 0 restore failed: {first:#}; rank 1 restore failed: {second:#}"
            )),
        }
    }
    fn verify_restore_ranks(
        &self,
        slots: [GdpSlotHandle; 2],
        pages: [&[KvPageHandle]; 2],
        snapshots: &[Vec<u8>; 2],
    ) -> Result<()> {
        let first = self.verify_state(slots[0], pages[0], &snapshots[0]);
        let second = self.verify_state(slots[1], pages[1], &snapshots[1]);
        match (first, second) {
            (Ok(()), Ok(())) => Ok(()),
            (Err(error), Ok(())) => Err(anyhow::anyhow!("rank 0 readback failed: {error:#}")),
            (Ok(()), Err(error)) => Err(anyhow::anyhow!("rank 1 readback failed: {error:#}")),
            (Err(first), Err(second)) => Err(anyhow::anyhow!(
                "rank 0 readback failed: {first:#}; rank 1 readback failed: {second:#}"
            )),
        }
    }
    fn restore_and_verify_ranks(
        &mut self,
        slots: [GdpSlotHandle; 2],
        pages: [&[KvPageHandle]; 2],
        snapshots: &[Vec<u8>; 2],
    ) -> Result<()> {
        self.restore_ranks(slots, pages, snapshots)?;
        self.verify_restore_ranks(slots, pages, snapshots)
    }
    fn restore_shared_ranks(
        &mut self,
        slots: [GdpSlotHandle; 2],
        pages: [&[KvPageHandle]; 2],
        snapshots: &[SharedRankSnapshot; 2],
    ) -> Result<()> {
        let owned = Zeroizing::new([snapshots[0].to_vec(), snapshots[1].to_vec()]);
        self.restore_ranks(slots, pages, &owned)
    }
    fn restore_and_verify_shared_ranks(
        &mut self,
        slots: [GdpSlotHandle; 2],
        pages: [&[KvPageHandle]; 2],
        snapshots: &[SharedRankSnapshot; 2],
    ) -> Result<()> {
        let owned = Zeroizing::new([snapshots[0].to_vec(), snapshots[1].to_vec()]);
        self.restore_and_verify_ranks(slots, pages, &owned)
    }
    fn supports_restore_resident(&self) -> bool {
        false
    }
    fn restore_resident_ranks(
        &mut self,
        slots: [GdpSlotHandle; 2],
        pages: [&[KvPageHandle]; 2],
        snapshots: &[Vec<u8>; 2],
    ) -> Result<()> {
        let _ = (slots, pages, snapshots);
        bail!("backend does not support resident KV fast-path restore")
    }
    fn restore_resident_shared_ranks(
        &mut self,
        slots: [GdpSlotHandle; 2],
        pages: [&[KvPageHandle]; 2],
        snapshots: &[SharedRankSnapshot; 2],
    ) -> Result<()> {
        let owned = Zeroizing::new([snapshots[0].to_vec(), snapshots[1].to_vec()]);
        self.restore_resident_ranks(slots, pages, &owned)
    }
    fn scrub_slot(&mut self, slot: GdpSlotHandle) -> Result<()>;
    fn supports_scrub_batch(&self) -> bool {
        false
    }
    fn scrub_batch_ranks(&mut self, _slots: &[GdpSlotHandle]) -> Result<()> {
        bail!("backend does not support paired batch scrubs")
    }
    fn scrub_ranks(&mut self, slots: [GdpSlotHandle; 2]) -> Result<()> {
        let first = self.scrub_slot(slots[0]);
        let second = self.scrub_slot(slots[1]);
        match (first, second) {
            (Ok(()), Ok(())) => Ok(()),
            (Err(error), Ok(())) => Err(anyhow::anyhow!("rank 0 scrub failed: {error:#}")),
            (Ok(()), Err(error)) => Err(anyhow::anyhow!("rank 1 scrub failed: {error:#}")),
            (Err(first), Err(second)) => Err(anyhow::anyhow!(
                "rank 0 scrub failed: {first:#}; rank 1 scrub failed: {second:#}"
            )),
        }
    }
    fn supports_decode_batch(&self) -> bool {
        false
    }
    fn supports_decode_batch_sampled(&self) -> bool {
        false
    }
    fn supports_mtp_batch(&self) -> bool {
        false
    }
    fn supports_verify_drafts(&self) -> bool {
        false
    }
    fn supports_verify_drafts_batch(&self) -> bool {
        false
    }
    fn verify_drafts_ranks_with(
        &mut self,
        slots: [GdpSlotHandle; 2],
        pages: [&[KvPageHandle]; 2],
        drafts: &[u32],
        request: &SamplingRequest,
    ) -> Result<[Vec<TokenEvent>; 2]> {
        let _ = (slots, pages, drafts, request);
        bail!("backend does not support lookup draft verification")
    }
    fn verify_drafts_batch_ranks_with(
        &mut self,
        slots: [&[GdpSlotHandle]; 2],
        pages: [&[&[KvPageHandle]]; 2],
        drafts: &[&[u32]],
        samplings: &[SamplingRequest],
    ) -> Result<[Vec<Vec<TokenEvent>>; 2]> {
        let _ = (slots, pages, drafts, samplings);
        bail!("backend does not support batched lookup draft verification")
    }
    fn decode_batch_ranks(
        &mut self,
        slots: [&[GdpSlotHandle]; 2],
        pages: [&[KvPageHandle]; 2],
        tokens: &[u32],
    ) -> Result<[Vec<TokenEvent>; 2]> {
        let _ = (slots, pages, tokens);
        bail!("backend does not support batched decode")
    }
    fn decode_batch_sampled_ranks(
        &mut self,
        slots: [&[GdpSlotHandle]; 2],
        pages: [&[KvPageHandle]; 2],
        tokens: &[u32],
        samplings: &[SamplingRequest],
    ) -> Result<[Vec<TokenEvent>; 2]> {
        let _ = (slots, pages, tokens, samplings);
        bail!("backend does not support sampled batched decode")
    }
    fn mtp_batch_ranks_with(
        &mut self,
        slots: [&[GdpSlotHandle]; 2],
        pages: [&[&[KvPageHandle]]; 2],
        depths: &[u8],
        samplings: &[SamplingRequest],
    ) -> Result<[Vec<Vec<TokenEvent>>; 2]> {
        let _ = (slots, pages, depths, samplings);
        bail!("backend does not support batched MTP verify")
    }
    fn mtp_batch_ranks_shared(
        &mut self,
        slots: [&[GdpSlotHandle]; 2],
        pages: [&[KvPageWindow]; 2],
        depths: &[u8],
        samplings: &[SamplingRequest],
    ) -> Result<[Vec<Vec<TokenEvent>>; 2]> {
        let rows = pages.map(|rank| rank.iter().map(AsRef::as_ref).collect::<Vec<_>>());
        self.mtp_batch_ranks_with(slots, [&rows[0], &rows[1]], depths, samplings)
    }
    fn set_green_ctx_split(&mut self, decode_sm_count: u32, prefill_sm_count: u32) -> Result<()> {
        let _ = (decode_sm_count, prefill_sm_count);
        Ok(())
    }
    fn device_info(&self) -> DeviceInfo;
}

#[test]
fn explicit_rank_erasure_includes_shortened_and_empty_capacity() {
    for capacity in [0, 1, 63, 64, 65, 4099, (1 << 20) + 17] {
        for len in [0, capacity / 2, capacity] {
            let mut rank = RankSnapshot(vec![0xa5; capacity]);
            rank.0.truncate(len);
            let base = rank.as_ptr();
            rank.zeroize();
            assert_eq!(rank.as_ptr(), base);
            assert_eq!(rank.len(), len);
            unsafe { rank.0.set_len(capacity) };
            assert!(rank.iter().all(|&byte| byte == 0), "{len} of {capacity}");
        }
    }
}
