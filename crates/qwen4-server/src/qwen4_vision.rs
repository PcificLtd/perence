use std::io::Read as _;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Duration;

use anyhow::{Context, bail};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use image::imageops::FilterType;

pub const VIT_DEPTH: usize = 27;
pub const VIT_HIDDEN_SIZE: usize = 1152;
pub const VIT_INTERMEDIATE_SIZE: usize = 4304;
pub const VIT_NUM_HEADS: usize = 16;
pub const VIT_HEAD_DIM: usize = 72;
pub const VIT_IN_CHANNELS: usize = 3;
pub const VIT_PATCH_SIZE: usize = 16;
pub const VIT_TEMPORAL_PATCH_SIZE: usize = 2;
pub const VIT_SPATIAL_MERGE_SIZE: usize = 2;
pub const VIT_NUM_POS_EMBED: usize = 2304;
pub const VIT_POS_GRID_SIZE: usize = 48;
pub const VIT_OUT_HIDDEN_SIZE: usize = 2048;

pub const VIT_PATCH_DIM: usize =
    VIT_IN_CHANNELS * VIT_TEMPORAL_PATCH_SIZE * VIT_PATCH_SIZE * VIT_PATCH_SIZE;
pub const VIT_ROPE_HALF_DIM: usize = VIT_HEAD_DIM / 2;
pub const VIT_ROPE_AXIS_DIM: usize = VIT_HEAD_DIM / 4;
pub const VIT_ROPE_THETA: f64 = 10_000.0;
pub const VIT_SMART_RESIZE_FACTOR: u32 = (VIT_PATCH_SIZE * VIT_SPATIAL_MERGE_SIZE) as u32;
pub const VIT_DEFAULT_MIN_PIXELS: u64 = 65_536;
pub const VIT_DEFAULT_MAX_PIXELS: u64 = 1_048_576;

#[derive(Debug, Clone)]
pub struct PreprocessedImage {
    pub content_hash: u64,
    pub grid_thw: (usize, usize, usize),
    pub num_patches: usize,
    pub num_merged_tokens: usize,
    pub patches_f32: Vec<f32>,
    pub rope_cos: Vec<f32>,
    pub rope_sin: Vec<f32>,
}

pub fn fast_content_hash64(bytes: &[u8]) -> u64 {
    const K1: u64 = 0x9e37_79b9_7f4a_7c15;
    const K2: u64 = 0xbf58_476d_1ce4_e5b9;
    const K3: u64 = 0x94d0_49bb_1331_11eb;

    let mut h = (bytes.len() as u64).wrapping_mul(K1) ^ 0xa076_1d64_78bd_642f;
    let (chunks, rem) = bytes.as_chunks::<8>();
    for &chunk in chunks {
        let word = u64::from_le_bytes(chunk);
        h = (h ^ word.wrapping_mul(K2)).rotate_left(27).wrapping_mul(K3);
    }
    if !rem.is_empty() {
        let mut tail = 0u64;
        for (i, &b) in rem.iter().enumerate() {
            tail |= u64::from(b) << (i * 8);
        }
        h = (h ^ tail.wrapping_mul(K2)).rotate_left(27).wrapping_mul(K3);
    }
    h ^= h >> 30;
    h = h.wrapping_mul(K2);
    h ^= h >> 27;
    h = h.wrapping_mul(K3);
    h ^ (h >> 31)
}

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

fn sha256_compress(state: &mut [u32; 8], block: &[u8]) {
    let mut w = [0u32; 64];
    for (i, word) in block.as_chunks::<4>().0.iter().enumerate() {
        w[i] = u32::from_be_bytes(*word);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ (!e & g);
        let t1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
    }
    for (slot, v) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
        *slot = slot.wrapping_add(v);
    }
}

pub fn hash_image_bytes_sha256(bytes: &[u8]) -> [u8; 32] {
    let mut state: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let (blocks, rem) = bytes.as_chunks::<64>();
    for block in blocks {
        sha256_compress(&mut state, block);
    }
    let mut tail = [0u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let tail_len = if rem.len() < 56 { 64 } else { 128 };
    let bit_len = (bytes.len() as u64).wrapping_mul(8);
    tail[tail_len - 8..tail_len].copy_from_slice(&bit_len.to_be_bytes());
    for block in tail[..tail_len].as_chunks::<64>().0 {
        sha256_compress(&mut state, block);
    }

    let mut out = [0u8; 32];
    for (dst, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(state) {
        dst.copy_from_slice(&word.to_be_bytes());
    }
    out
}

pub fn sha256_hex(digest: &[u8; 32]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

pub const PERENCE_SHA256_PREFIX: &str = "perence-sha256:";

pub const DEFAULT_MAX_HTTPS_IMAGE_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VisionImageInput {
    Bytes { sha256: [u8; 32], bytes: Vec<u8> },
    HashRef([u8; 32]),
}

impl VisionImageInput {
    pub fn sha256(&self) -> [u8; 32] {
        match self {
            Self::Bytes { sha256, .. } => *sha256,
            Self::HashRef(digest) => *digest,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionUrlPolicy {
    pub allow_https: bool,
    pub allowed_host_suffixes: Vec<String>,
    pub https_timeout: Duration,
    pub max_https_bytes: usize,
    pub allow_local_files: bool,
    pub allowed_local_dirs: Vec<std::path::PathBuf>,
}

impl Default for VisionUrlPolicy {
    fn default() -> Self {
        Self {
            allow_https: false,
            allowed_host_suffixes: Vec::new(),
            https_timeout: Duration::from_secs(10),
            max_https_bytes: DEFAULT_MAX_HTTPS_IMAGE_BYTES,
            allow_local_files: false,
            allowed_local_dirs: Vec::new(),
        }
    }
}

impl VisionUrlPolicy {
    pub fn from_env() -> Self {
        let allow = std::env::var("QWEN4_ALLOW_HTTPS_IMAGES").ok();
        let hosts = std::env::var("QWEN4_HTTPS_IMAGE_HOSTS").ok();
        let allow_local = std::env::var("QWEN4_ALLOW_LOCAL_IMAGES").ok();
        let local_dirs = std::env::var("QWEN4_LOCAL_IMAGE_DIRS").ok();
        Self::from_env_values_with_local(
            allow.as_deref(),
            hosts.as_deref(),
            allow_local.as_deref(),
            local_dirs.as_deref(),
        )
    }

    pub fn from_env_values(allow_https: Option<&str>, hosts: Option<&str>) -> Self {
        Self::from_env_values_with_local(allow_https, hosts, None, None)
    }

    pub fn from_env_values_with_local(
        allow_https: Option<&str>,
        hosts: Option<&str>,
        allow_local: Option<&str>,
        local_dirs: Option<&str>,
    ) -> Self {
        let parse_bool = |raw: Option<&str>| {
            raw.is_some_and(|v| {
                matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "yes" | "on"
                )
            })
        };
        let allow_https = parse_bool(allow_https);
        let allowed_host_suffixes = hosts
            .unwrap_or_default()
            .split(',')
            .map(|h| h.trim().trim_start_matches('.').to_ascii_lowercase())
            .filter(|h| !h.is_empty())
            .collect();
        let allow_local_files = parse_bool(allow_local);
        let allowed_local_dirs = local_dirs
            .unwrap_or_default()
            .split(',')
            .map(str::trim)
            .filter(|d| !d.is_empty())
            .map(std::path::PathBuf::from)
            .collect();
        Self {
            allow_https,
            allowed_host_suffixes,
            allow_local_files,
            allowed_local_dirs,
            ..Self::default()
        }
    }

    pub fn resolve_allowed_local_path(&self, raw_path: &str) -> anyhow::Result<std::path::PathBuf> {
        if !self.allow_local_files {
            bail!(
                "local file image reads are disabled by default; set QWEN4_ALLOW_LOCAL_IMAGES=1 and QWEN4_LOCAL_IMAGE_DIRS=<dirs> to allow local paths"
            );
        }
        if self.allowed_local_dirs.is_empty() {
            bail!(
                "local file image reads require at least one allowlisted directory in QWEN4_LOCAL_IMAGE_DIRS"
            );
        }
        let canon = match std::fs::canonicalize(raw_path) {
            Ok(p) if p.is_file() => p,
            _ => bail!("local image path is not permitted or unreadable"),
        };
        let allowed = self.allowed_local_dirs.iter().any(|dir| {
            std::fs::canonicalize(dir).is_ok_and(|canon_dir| canon.starts_with(&canon_dir))
        });
        if !allowed {
            bail!("local image path is not permitted or unreadable");
        }
        Ok(canon)
    }

    pub fn https_host_allowed(&self, url: &str) -> bool {
        let Some(host) = https_url_host(url) else {
            return false;
        };
        self.allowed_host_suffixes.is_empty()
            || self.allowed_host_suffixes.iter().any(|suffix| {
                host == *suffix
                    || host
                        .strip_suffix(suffix.as_str())
                        .is_some_and(|prefix| prefix.ends_with('.'))
            })
    }
}

fn https_url_host(url: &str) -> Option<String> {
    let rest = url.trim().strip_prefix("https://")?;
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    let host_port = authority.rsplit_once('@').map_or(authority, |(_, h)| h);
    let host = match host_port.strip_prefix('[') {
        Some(v6) => v6.split(']').next().unwrap_or_default(),
        None => host_port.split(':').next().unwrap_or_default(),
    };
    (!host.is_empty()).then(|| host.to_ascii_lowercase())
}

fn parse_sha256_ref(prefix: &str, hex: &str) -> anyhow::Result<[u8; 32]> {
    let hex = hex.trim();
    if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        bail!("`{prefix}` reference must be exactly 64 hex characters");
    }
    let mut digest = [0u8; 32];
    for (dst, pair) in digest.iter_mut().zip(hex.as_bytes().as_chunks::<2>().0) {
        let pair = std::str::from_utf8(pair).context("non-UTF-8 hex digest")?;
        *dst = u8::from_str_radix(pair, 16).context("invalid hex digest")?;
    }
    Ok(digest)
}

fn fetch_https_image(url: &str, policy: &VisionUrlPolicy) -> anyhow::Result<Vec<u8>> {
    let timeout_secs = policy.https_timeout.as_secs().max(1).to_string();
    let cap = policy.max_https_bytes;
    let mut child = Command::new("curl")
        .args(["--silent", "--show-error", "--fail", "--proto", "=https"])
        .args([
            "--max-time",
            &timeout_secs,
            "--max-filesize",
            &cap.to_string(),
        ])
        .args(["--output", "-", url])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("failed to spawn `curl` for HTTPS image fetch")?;
    let mut bytes = Vec::new();
    child
        .stdout
        .take()
        .context("curl stdout unavailable")?
        .take(cap as u64 + 1)
        .read_to_end(&mut bytes)
        .context("failed to read HTTPS image body")?;
    if bytes.len() > cap {
        let _ = child.kill();
        let _ = child.wait();
        bail!("HTTPS image exceeds the {cap}-byte cap");
    }
    let out = child
        .wait_with_output()
        .context("failed to wait for curl")?;
    if !out.status.success() {
        bail!(
            "HTTPS image fetch failed ({}): {}",
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(bytes)
}

pub fn resolve_image_input_with_aliases(
    url: &str,
    policy: &VisionUrlPolicy,
    extra_prefixes: &[&str],
) -> anyhow::Result<VisionImageInput> {
    let trimmed = url.trim();
    for prefix in std::iter::once(PERENCE_SHA256_PREFIX).chain(extra_prefixes.iter().copied()) {
        if let Some(hex) = trimmed.strip_prefix(prefix) {
            return parse_sha256_ref(prefix, hex).map(VisionImageInput::HashRef);
        }
    }
    let bytes = load_image_from_url_with_policy(url, policy)?;
    Ok(VisionImageInput::Bytes {
        sha256: hash_image_bytes_sha256(&bytes),
        bytes,
    })
}

pub fn resolve_image_input(
    url: &str,
    policy: &VisionUrlPolicy,
) -> anyhow::Result<VisionImageInput> {
    resolve_image_input_with_aliases(url, policy, &[])
}

pub fn is_vit_aligned(height: u32, width: u32) -> bool {
    let factor = VIT_SMART_RESIZE_FACTOR;
    height > 0 && width > 0 && height.is_multiple_of(factor) && width.is_multiple_of(factor)
}

#[inline]
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if v.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let rounding_bias = 0x7fff + ((bits >> 16) & 1);
    ((bits + rounding_bias) >> 16) as u16
}

pub fn f32_slice_to_bf16(src: &[f32]) -> Vec<u16> {
    src.iter().map(|&v| f32_to_bf16(v)).collect()
}

pub fn bf16_slice_to_f32(src: &[u16]) -> Vec<f32> {
    src.iter().map(|&b| bf16_to_f32(b)).collect()
}

pub fn smart_resize(
    height: u32,
    width: u32,
    factor: u32,
    min_pixels: u64,
    max_pixels: u64,
) -> (u32, u32) {
    let factor = factor.max(1);
    let h = height.max(1) as f64;
    let w = width.max(1) as f64;
    let f = factor as f64;
    let factor_u64 = factor as u64;

    let mut h_bar = ((h / f).round() as u64).max(1) * factor_u64;
    let mut w_bar = ((w / f).round() as u64).max(1) * factor_u64;

    if max_pixels > 0 && h_bar.saturating_mul(w_bar) > max_pixels {
        let beta = ((h * w) / (max_pixels as f64)).sqrt();
        h_bar = ((h / beta / f).floor() as u64).max(1) * factor_u64;
        w_bar = ((w / beta / f).floor() as u64).max(1) * factor_u64;
    } else if min_pixels > 0 && h_bar.saturating_mul(w_bar) < min_pixels {
        let beta = ((min_pixels as f64) / (h * w)).sqrt();
        h_bar = ((h * beta / f).ceil() as u64).max(1) * factor_u64;
        w_bar = ((w * beta / f).ceil() as u64).max(1) * factor_u64;
    }

    (h_bar as u32, w_bar as u32)
}

pub fn is_jpeg_bytes(bytes: &[u8]) -> bool {
    bytes.len() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF
}

#[inline]
fn catmull_rom_weight(x: f32) -> f32 {
    let ax = x.abs();
    if ax < 1.0 {
        1.5 * ax * ax * ax - 2.5 * ax * ax + 1.0
    } else if ax < 2.0 {
        -0.5 * ax * ax * ax + 2.5 * ax * ax - 4.0 * ax + 2.0
    } else {
        0.0
    }
}

pub fn gpu_resize_norm_patchify_rgb_ref(
    src_rgb: &[u8],
    src_h: u32,
    src_w: u32,
    max_pixels: u64,
) -> anyhow::Result<PreprocessedImage> {
    if src_h == 0 || src_w == 0 {
        bail!("source RGB image has zero dimensions ({src_w}x{src_h})");
    }
    let expected_len = (src_h as usize)
        .saturating_mul(src_w as usize)
        .saturating_mul(VIT_IN_CHANNELS);
    if src_rgb.len() < expected_len {
        bail!(
            "source RGB slice len {} < expected {expected_len}",
            src_rgb.len()
        );
    }
    let effective_max = if max_pixels == 0 {
        VIT_DEFAULT_MAX_PIXELS
    } else {
        max_pixels
    };
    let effective_min = VIT_DEFAULT_MIN_PIXELS.min(effective_max);
    let (dst_h, dst_w) = smart_resize(
        src_h,
        src_w,
        VIT_SMART_RESIZE_FACTOR,
        effective_min,
        effective_max,
    );
    let grid_t = 1usize;
    let grid_h = (dst_h as usize) / VIT_PATCH_SIZE;
    let grid_w = (dst_w as usize) / VIT_PATCH_SIZE;
    let num_patches = grid_t * grid_h * grid_w;
    let blocks_h = grid_h / VIT_SPATIAL_MERGE_SIZE;
    let blocks_w = grid_w / VIT_SPATIAL_MERGE_SIZE;
    let num_merged_tokens = grid_t * blocks_h * blocks_w;
    let mut patches_f32 = vec![0.0f32; num_patches * VIT_PATCH_DIM];
    let scale_y = (src_h as f32) / (dst_h as f32);
    let scale_x = (src_w as f32) / (dst_w as f32);
    let src_h_i = src_h as i32;
    let src_w_i = src_w as i32;

    for p in 0..num_patches {
        let block_idx = p / 4;
        let sub_idx = p % 4;
        let bh = block_idx / blocks_w;
        let bw = block_idx % blocks_w;
        let mh = sub_idx / 2;
        let mw = sub_idx % 2;
        let y0 = (bh * 2 + mh) * VIT_PATCH_SIZE;
        let x0 = (bw * 2 + mw) * VIT_PATCH_SIZE;
        let out_base = p * VIT_PATCH_DIM;

        for ph in 0..VIT_PATCH_SIZE {
            let dy = (y0 + ph) as f32;
            let sy = (dy + 0.5) * scale_y - 0.5;
            let iy0 = sy.floor() as i32;
            let fy = sy - (iy0 as f32);
            let wy = [
                catmull_rom_weight(fy + 1.0),
                catmull_rom_weight(fy),
                catmull_rom_weight(fy - 1.0),
                catmull_rom_weight(fy - 2.0),
            ];
            for pw in 0..VIT_PATCH_SIZE {
                let dx = (x0 + pw) as f32;
                let sx = (dx + 0.5) * scale_x - 0.5;
                let ix0 = sx.floor() as i32;
                let fx = sx - (ix0 as f32);
                let wx = [
                    catmull_rom_weight(fx + 1.0),
                    catmull_rom_weight(fx),
                    catmull_rom_weight(fx - 1.0),
                    catmull_rom_weight(fx - 2.0),
                ];
                let mut acc = [0.0f32; 3];
                let mut wsum = 0.0f32;
                for (ky, &wy_k) in wy.iter().enumerate() {
                    let sy_i = (iy0 + ky as i32 - 1).clamp(0, src_h_i - 1) as usize;
                    for (kx, &wx_k) in wx.iter().enumerate() {
                        let sx_i = (ix0 + kx as i32 - 1).clamp(0, src_w_i - 1) as usize;
                        let w = wy_k * wx_k;
                        wsum += w;
                        let base = (sy_i * (src_w as usize) + sx_i) * 3;
                        acc[0] += w * (src_rgb[base] as f32);
                        acc[1] += w * (src_rgb[base + 1] as f32);
                        acc[2] += w * (src_rgb[base + 2] as f32);
                    }
                }
                let inv_w = if wsum.abs() > 1e-12 { 1.0 / wsum } else { 1.0 };
                let spatial = ph * VIT_PATCH_SIZE + pw;
                for c in 0..3 {
                    let px = (acc[c] * inv_w).clamp(0.0, 255.0);
                    let norm = (px / 255.0 - 0.5) / 0.5;
                    patches_f32[out_base + c * 512 + spatial] = norm;
                    patches_f32[out_base + c * 512 + 256 + spatial] = norm;
                }
            }
        }
    }
    let grid_thw = (grid_t, grid_h, grid_w);
    let (rope_cos, rope_sin) = compute_vit_2d_rope(grid_thw);
    Ok(PreprocessedImage {
        content_hash: fast_content_hash64(&src_rgb[..expected_len]),
        grid_thw,
        num_patches,
        num_merged_tokens,
        patches_f32,
        rope_cos,
        rope_sin,
    })
}

pub fn preprocess_image_bytes(bytes: &[u8], max_pixels: u64) -> anyhow::Result<PreprocessedImage> {
    if bytes.is_empty() {
        bail!("image byte payload is empty");
    }
    let content_hash = fast_content_hash64(bytes);
    let decoded = image::load_from_memory(bytes).context("failed to decode image bytes")?;
    let rgb = decoded.to_rgb8();
    let (orig_w, orig_h) = rgb.dimensions();
    if orig_w == 0 || orig_h == 0 {
        bail!("decoded image has zero dimensions ({orig_w}x{orig_h})");
    }

    let effective_max = if max_pixels == 0 {
        VIT_DEFAULT_MAX_PIXELS
    } else {
        max_pixels
    };
    let effective_min = VIT_DEFAULT_MIN_PIXELS.min(effective_max);
    let (new_h, new_w) = smart_resize(
        orig_h,
        orig_w,
        VIT_SMART_RESIZE_FACTOR,
        effective_min,
        effective_max,
    );

    let resized = if new_w == orig_w && new_h == orig_h {
        rgb
    } else {
        image::imageops::resize(&rgb, new_w, new_h, FilterType::CatmullRom)
    };

    let grid_t = 1usize;
    let grid_h = (new_h as usize) / VIT_PATCH_SIZE;
    let grid_w = (new_w as usize) / VIT_PATCH_SIZE;
    if grid_h == 0
        || grid_w == 0
        || !grid_h.is_multiple_of(VIT_SPATIAL_MERGE_SIZE)
        || !grid_w.is_multiple_of(VIT_SPATIAL_MERGE_SIZE)
    {
        bail!(
            "resized dimensions ({new_h}x{new_w}) produced invalid patch grid ({grid_h}x{grid_w})"
        );
    }

    let num_patches = grid_t * grid_h * grid_w;
    let blocks_h = grid_h / VIT_SPATIAL_MERGE_SIZE;
    let blocks_w = grid_w / VIT_SPATIAL_MERGE_SIZE;
    let num_merged_tokens = grid_t * blocks_h * blocks_w;
    let raw_rgb = resized.as_raw();
    let img_w = new_w as usize;

    let mut patches_f32 = Vec::with_capacity(num_patches * VIT_PATCH_DIM);
    let spatial_patch_area = VIT_PATCH_SIZE * VIT_PATCH_SIZE;

    for bh in 0..blocks_h {
        for bw in 0..blocks_w {
            for mh in 0..VIT_SPATIAL_MERGE_SIZE {
                let y0 = (bh * VIT_SPATIAL_MERGE_SIZE + mh) * VIT_PATCH_SIZE;
                for mw in 0..VIT_SPATIAL_MERGE_SIZE {
                    let x0 = (bw * VIT_SPATIAL_MERGE_SIZE + mw) * VIT_PATCH_SIZE;
                    for c in 0..VIT_IN_CHANNELS {
                        let start = patches_f32.len();
                        for ph in 0..VIT_PATCH_SIZE {
                            let row_base = ((y0 + ph) * img_w + x0) * VIT_IN_CHANNELS + c;
                            for pw in 0..VIT_PATCH_SIZE {
                                let px = raw_rgb[row_base + pw * VIT_IN_CHANNELS];
                                patches_f32.push(((px as f32) / 255.0 - 0.5) / 0.5);
                            }
                        }
                        for _ in 1..VIT_TEMPORAL_PATCH_SIZE {
                            patches_f32.extend_from_within(start..start + spatial_patch_area);
                        }
                    }
                }
            }
        }
    }

    let grid_thw = (grid_t, grid_h, grid_w);
    let (rope_cos, rope_sin) = compute_vit_2d_rope(grid_thw);

    Ok(PreprocessedImage {
        content_hash,
        grid_thw,
        num_patches,
        num_merged_tokens,
        patches_f32,
        rope_cos,
        rope_sin,
    })
}

pub fn load_image_from_url(url: &str) -> anyhow::Result<Vec<u8>> {
    load_image_from_url_with_policy(url, &VisionUrlPolicy::from_env())
}

pub fn load_image_from_url_with_policy(
    url: &str,
    policy: &VisionUrlPolicy,
) -> anyhow::Result<Vec<u8>> {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        bail!("image_url is empty");
    }
    if trimmed.starts_with(PERENCE_SHA256_PREFIX) {
        bail!(
            "`{PERENCE_SHA256_PREFIX}` is a hash-only image reference with no bytes; it can only be served from the L3 vision cache"
        );
    }
    if trimmed.starts_with("https://") {
        if !policy.allow_https {
            bail!(
                "unsupported image URL scheme `https://`; set QWEN4_ALLOW_HTTPS_IMAGES=1 to fetch HTTPS images"
            );
        }
        if !policy.https_host_allowed(trimmed) {
            bail!(
                "image URL host is not in the HTTPS image host allowlist (QWEN4_HTTPS_IMAGE_HOSTS)"
            );
        }
        return fetch_https_image(trimmed, policy);
    }

    if let Some(rest) = trimmed.strip_prefix("data:") {
        let Some((meta, payload)) = rest.split_once(',') else {
            bail!("malformed data URI: missing ',' separator");
        };
        let meta_lower = meta.to_ascii_lowercase();
        if !meta_lower.starts_with("image/") {
            bail!("unsupported data URI media type `{meta}`; expected `data:image/...;base64,...`");
        }
        if !meta_lower
            .split(';')
            .any(|part| part.trim() == "base64")
        {
            bail!("unsupported data URI encoding in `{meta}`; expected `;base64`");
        }
        if !payload.bytes().any(|b| b.is_ascii_whitespace()) {
            return BASE64_STANDARD
                .decode(payload.as_bytes())
                .context("failed to base64-decode image data URI");
        }
        let cleaned: Vec<u8> = payload
            .bytes()
            .filter(|b| !b.is_ascii_whitespace())
            .collect();
        return BASE64_STANDARD
            .decode(&cleaned)
            .context("failed to base64-decode image data URI");
    }

    if let Some(file_path) = trimmed.strip_prefix("file://") {
        let path_str = file_path
            .strip_prefix("localhost")
            .unwrap_or(file_path);
        if path_str.is_empty() {
            bail!("empty path in file:// image URL");
        }
        let allowed = policy.resolve_allowed_local_path(path_str)?;
        return std::fs::read(&allowed)
            .with_context(|| format!("failed to read local image at `{}`", allowed.display()));
    }

    if let Some((scheme, _)) = trimmed.split_once("://")
        && !scheme.is_empty()
        && scheme
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
    {
        bail!(
            "unsupported image URL scheme `{scheme}://`; provide a `data:image/...;base64,...` URI"
        );
    }

    let looks_local = trimmed.starts_with('/')
        || trimmed.starts_with("./")
        || trimmed.starts_with("../")
        || (policy.allow_local_files && Path::new(trimmed).is_file());
    if looks_local {
        let allowed = policy.resolve_allowed_local_path(trimmed)?;
        return std::fs::read(&allowed)
            .map_err(|_| anyhow::anyhow!("local image path is not permitted or unreadable"));
    }

    bail!(
        "unsupported or non-existent image URL `{trimmed}`; provide a `data:image/...;base64,...` URI"
    )
}

fn parallel_try_map<T, F>(len: usize, f: F) -> anyhow::Result<Vec<T>>
where
    T: Send,
    F: Fn(usize) -> anyhow::Result<T> + Sync,
{
    if len == 0 {
        return Ok(Vec::new());
    }
    if len == 1 {
        return Ok(vec![f(0)?]);
    }
    qwen4_core::thread_affinity::vision_ecore_pool().parallel_try_map(len, f)
}

pub fn preprocess_images_bytes_parallel<T: AsRef<[u8]> + Sync>(
    images: &[T],
    max_pixels: u64,
) -> anyhow::Result<Vec<PreprocessedImage>> {
    parallel_try_map(images.len(), |idx| {
        preprocess_image_bytes(images[idx].as_ref(), max_pixels)
            .with_context(|| format!("failed to preprocess image {idx} for Qwen3-VL"))
    })
}

pub fn preprocess_image_urls_parallel<S: AsRef<str> + Sync>(
    urls: &[S],
    max_pixels: u64,
) -> anyhow::Result<Vec<PreprocessedImage>> {
    parallel_try_map(urls.len(), |idx| {
        let bytes = load_image_from_url(urls[idx].as_ref())
            .with_context(|| format!("failed to load image {idx} URL"))?;
        preprocess_image_bytes(&bytes, max_pixels)
            .with_context(|| format!("failed to preprocess image {idx} for Qwen3-VL"))
    })
}

pub fn interpolate_pos_embed(
    pos_embed_bf16_u16: &[u16],
    grid_thw: (usize, usize, usize),
) -> Vec<f32> {
    let expected_len = VIT_NUM_POS_EMBED * VIT_HIDDEN_SIZE;
    assert_eq!(
        pos_embed_bf16_u16.len(),
        expected_len,
        "pos_embed_bf16_u16 must have length {expected_len} (2304 * 1152)"
    );
    let (t, h, w) = grid_thw;
    assert!(
        h > 0 && w > 0 && h.is_multiple_of(VIT_SPATIAL_MERGE_SIZE) && w.is_multiple_of(VIT_SPATIAL_MERGE_SIZE),
        "grid_thw ({t}, {h}, {w}) must have positive even h and w"
    );
    if t == 0 {
        return Vec::new();
    }

    let side = VIT_POS_GRID_SIZE;
    let max_idx = side - 1;

    let linspace_coords = |n: usize| -> Vec<(usize, usize, f32)> {
        let mut out = Vec::with_capacity(n);
        let denom = if n > 1 { (n - 1) as f64 } else { 1.0 };
        for i in 0..n {
            let pos = if n > 1 {
                (i as f64) * (max_idx as f64) / denom
            } else {
                0.0
            };
            let fl = (pos.floor() as usize).min(max_idx);
            let cl = (fl + 1).min(max_idx);
            let frac = (pos - (fl as f64)) as f32;
            out.push((fl, cl, frac));
        }
        out
    };

    let h_coords = linspace_coords(h);
    let w_coords = linspace_coords(w);
    let blocks_h = h / VIT_SPATIAL_MERGE_SIZE;
    let blocks_w = w / VIT_SPATIAL_MERGE_SIZE;
    let spatial_floats = h * w * VIT_HIDDEN_SIZE;

    let mut out = vec![0.0_f32; t * spatial_floats];

    let mut patch_idx = 0usize;
    for bh in 0..blocks_h {
        for bw in 0..blocks_w {
            for mh in 0..VIT_SPATIAL_MERGE_SIZE {
                let iy = bh * VIT_SPATIAL_MERGE_SIZE + mh;
                let (hf, hc, dh) = h_coords[iy];
                let row0_base = hf * side;
                let row1_base = hc * side;
                for mw in 0..VIT_SPATIAL_MERGE_SIZE {
                    let ix = bw * VIT_SPATIAL_MERGE_SIZE + mw;
                    let (wf, wc, dw) = w_coords[ix];

                    let w00 = (1.0 - dh) * (1.0 - dw);
                    let w01 = (1.0 - dh) * dw;
                    let w10 = dh * (1.0 - dw);
                    let w11 = dh * dw;

                    let s00 = &pos_embed_bf16_u16[(row0_base + wf) * VIT_HIDDEN_SIZE..];
                    let s01 = &pos_embed_bf16_u16[(row0_base + wc) * VIT_HIDDEN_SIZE..];
                    let s10 = &pos_embed_bf16_u16[(row1_base + wf) * VIT_HIDDEN_SIZE..];
                    let s11 = &pos_embed_bf16_u16[(row1_base + wc) * VIT_HIDDEN_SIZE..];

                    let dst = &mut out
                        [patch_idx * VIT_HIDDEN_SIZE..(patch_idx + 1) * VIT_HIDDEN_SIZE];
                    for d in 0..VIT_HIDDEN_SIZE {
                        dst[d] = w00 * bf16_to_f32(s00[d])
                            + w01 * bf16_to_f32(s01[d])
                            + w10 * bf16_to_f32(s10[d])
                            + w11 * bf16_to_f32(s11[d]);
                    }
                    patch_idx += 1;
                }
            }
        }
    }

    for frame in 1..t {
        let dst_start = frame * spatial_floats;
        out.copy_within(0..spatial_floats, dst_start);
    }

    out
}

pub fn interpolate_pos_embed_batch(
    pos_embed_bf16_u16: &[u16],
    grids: &[(usize, usize, usize)],
) -> Vec<f32> {
    if grids.is_empty() {
        return Vec::new();
    }
    if grids.len() == 1 {
        return interpolate_pos_embed(pos_embed_bf16_u16, grids[0]);
    }

    let per_image = parallel_try_map(grids.len(), |idx| {
        Ok(interpolate_pos_embed(pos_embed_bf16_u16, grids[idx]))
    })
    .expect("infallible pos_embed interpolation");

    let total_floats: usize = per_image.iter().map(Vec::len).sum();
    let mut all = Vec::with_capacity(total_floats);
    for chunk in per_image {
        all.extend_from_slice(&chunk);
    }
    all
}

pub fn compute_vit_2d_rope(grid_thw: (usize, usize, usize)) -> (Vec<f32>, Vec<f32>) {
    let (t, h, w) = grid_thw;
    assert!(
        h > 0 && w > 0 && h.is_multiple_of(VIT_SPATIAL_MERGE_SIZE) && w.is_multiple_of(VIT_SPATIAL_MERGE_SIZE),
        "grid_thw ({t}, {h}, {w}) must have positive even h and w"
    );
    if t == 0 {
        return (Vec::new(), Vec::new());
    }

    let mut inv_freq = [0.0_f64; VIT_ROPE_AXIS_DIM];
    for (i, slot) in inv_freq.iter_mut().enumerate() {
        let exp = ((2 * i) as f64) / (VIT_ROPE_HALF_DIM as f64);
        *slot = 1.0 / VIT_ROPE_THETA.powf(exp);
    }

    let blocks_h = h / VIT_SPATIAL_MERGE_SIZE;
    let blocks_w = w / VIT_SPATIAL_MERGE_SIZE;
    let spatial_len = h * w * VIT_ROPE_HALF_DIM;
    let mut cos_tbl = Vec::with_capacity(t * spatial_len);
    let mut sin_tbl = Vec::with_capacity(t * spatial_len);

    for bh in 0..blocks_h {
        for bw in 0..blocks_w {
            for mh in 0..VIT_SPATIAL_MERGE_SIZE {
                let pos_h = (bh * VIT_SPATIAL_MERGE_SIZE + mh) as f64;
                for mw in 0..VIT_SPATIAL_MERGE_SIZE {
                    let pos_w = (bw * VIT_SPATIAL_MERGE_SIZE + mw) as f64;
                    for &freq in &inv_freq {
                        let angle = pos_h * freq;
                        cos_tbl.push(angle.cos() as f32);
                        sin_tbl.push(angle.sin() as f32);
                    }
                    for &freq in &inv_freq {
                        let angle = pos_w * freq;
                        cos_tbl.push(angle.cos() as f32);
                        sin_tbl.push(angle.sin() as f32);
                    }
                }
            }
        }
    }

    for _ in 1..t {
        cos_tbl.extend_from_within(0..spatial_len);
        sin_tbl.extend_from_within(0..spatial_len);
    }

    (cos_tbl, sin_tbl)
}

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VitTensorSpec {
    pub name: String,
    pub num_elems: usize,
}

impl VitTensorSpec {
    pub fn byte_len(&self) -> usize {
        self.num_elems * 2
    }
}

pub fn vit_tensor_specs() -> Vec<VitTensorSpec> {
    const VIT_QKV_DIM: usize = VIT_HIDDEN_SIZE * 3;
    const VIT_MERGER_HIDDEN_SIZE: usize =
        VIT_HIDDEN_SIZE * VIT_SPATIAL_MERGE_SIZE * VIT_SPATIAL_MERGE_SIZE;

    let mut specs = Vec::with_capacity(333);
    let mut push = |suffix: String, num_elems: usize| {
        specs.push(VitTensorSpec {
            name: format!("model.visual.{suffix}"),
            num_elems,
        });
    };

    push(
        "pos_embed.weight".to_string(),
        VIT_NUM_POS_EMBED * VIT_HIDDEN_SIZE,
    );
    push(
        "patch_embed.proj.weight".to_string(),
        VIT_HIDDEN_SIZE * VIT_PATCH_DIM,
    );
    push("patch_embed.proj.bias".to_string(), VIT_HIDDEN_SIZE);

    for i in 0..VIT_DEPTH {
        let pfx = format!("blocks.{i}");
        push(format!("{pfx}.norm1.weight"), VIT_HIDDEN_SIZE);
        push(format!("{pfx}.norm1.bias"), VIT_HIDDEN_SIZE);
        push(format!("{pfx}.norm2.weight"), VIT_HIDDEN_SIZE);
        push(format!("{pfx}.norm2.bias"), VIT_HIDDEN_SIZE);
        push(
            format!("{pfx}.attn.qkv.weight"),
            VIT_QKV_DIM * VIT_HIDDEN_SIZE,
        );
        push(format!("{pfx}.attn.qkv.bias"), VIT_QKV_DIM);
        push(
            format!("{pfx}.attn.proj.weight"),
            VIT_HIDDEN_SIZE * VIT_HIDDEN_SIZE,
        );
        push(format!("{pfx}.attn.proj.bias"), VIT_HIDDEN_SIZE);
        push(
            format!("{pfx}.mlp.linear_fc1.weight"),
            VIT_INTERMEDIATE_SIZE * VIT_HIDDEN_SIZE,
        );
        push(format!("{pfx}.mlp.linear_fc1.bias"), VIT_INTERMEDIATE_SIZE);
        push(
            format!("{pfx}.mlp.linear_fc2.weight"),
            VIT_HIDDEN_SIZE * VIT_INTERMEDIATE_SIZE,
        );
        push(format!("{pfx}.mlp.linear_fc2.bias"), VIT_HIDDEN_SIZE);
    }

    push("merger.norm.weight".to_string(), VIT_HIDDEN_SIZE);
    push("merger.norm.bias".to_string(), VIT_HIDDEN_SIZE);
    push(
        "merger.linear_fc1.weight".to_string(),
        VIT_MERGER_HIDDEN_SIZE * VIT_MERGER_HIDDEN_SIZE,
    );
    push("merger.linear_fc1.bias".to_string(), VIT_MERGER_HIDDEN_SIZE);
    push(
        "merger.linear_fc2.weight".to_string(),
        VIT_OUT_HIDDEN_SIZE * VIT_MERGER_HIDDEN_SIZE,
    );
    push("merger.linear_fc2.bias".to_string(), VIT_OUT_HIDDEN_SIZE);

    specs
}

pub fn flat_header_has_vision(header: &qwen4_weights::FlatImageHeader) -> bool {
    let by_name: std::collections::HashMap<&str, u64> = header
        .tensors
        .iter()
        .map(|t| (t.name.as_str(), t.len))
        .collect();
    vit_tensor_specs()
        .iter()
        .all(|spec| by_name.get(spec.name.as_str()) == Some(&(spec.byte_len() as u64)))
}

pub fn vit_attn_launch_config(
    num_patches: usize,
    use_bf16_sm120: bool,
) -> ((u32, u32, u32), (u32, u32, u32)) {
    if use_bf16_sm120 {
        (
            (VIT_NUM_HEADS as u32, (num_patches as u32).div_ceil(8), 1),
            (256, 1, 1),
        )
    } else {
        ((VIT_NUM_HEADS as u32, num_patches as u32, 1), (128, 1, 1))
    }
}

pub const VIT_PACKED_INPUT_ALIGN: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VitPackedInputLayout {
    pub patches_offset: usize,
    pub patches_bytes: usize,
    pub cos_offset: usize,
    pub cos_bytes: usize,
    pub sin_offset: usize,
    pub sin_bytes: usize,
    pub cu_seqlens_offset: usize,
    pub cu_seqlens_bytes: usize,
    pub grid_thw_offset: usize,
    pub grid_thw_bytes: usize,
    pub pos_embed_offset: usize,
    pub pos_embed_bytes: usize,
    pub total_bytes: usize,
}

pub fn compute_img_patch_offsets(grids: &[(usize, usize, usize)]) -> Vec<i32> {
    let mut offsets = Vec::with_capacity(grids.len() + 1);
    let mut running = 0i32;
    offsets.push(0);
    for &(t, h, w) in grids {
        running += (t * h * w) as i32;
        offsets.push(running);
    }
    offsets
}

pub fn vit_tc_attn_grid(num_patches: usize) -> (u32, u32, u32) {
    (16, num_patches.div_ceil(64).max(1) as u32, 1)
}

pub fn vit_bias_gelu_bf16_grid(m: usize, n_out: usize) -> (u32, u32, u32) {
    let work_items = if n_out.is_multiple_of(8) {
        m * (n_out / 8)
    } else {
        m * n_out
    };
    (work_items.div_ceil(256).max(1) as u32, 1, 1)
}

impl VitPackedInputLayout {
    #[inline]
    fn align_up(n: usize) -> usize {
        n.div_ceil(VIT_PACKED_INPUT_ALIGN) * VIT_PACKED_INPUT_ALIGN
    }

    pub fn compute(
        total_patches: usize,
        cu_seqlens_len: usize,
        num_images: usize,
        include_pos_embed: bool,
    ) -> Self {
        let patches_offset = 0usize;
        let patches_bytes = total_patches * VIT_PATCH_DIM * 4;
        let cos_offset = Self::align_up(patches_offset + patches_bytes);
        let cos_bytes = total_patches * VIT_ROPE_HALF_DIM * 4;
        let sin_offset = Self::align_up(cos_offset + cos_bytes);
        let sin_bytes = total_patches * VIT_ROPE_HALF_DIM * 4;
        let cu_seqlens_offset = Self::align_up(sin_offset + sin_bytes);
        let cu_seqlens_bytes = cu_seqlens_len * 4;
        let grid_thw_offset = Self::align_up(cu_seqlens_offset + cu_seqlens_bytes);
        let grid_thw_bytes = num_images * 3 * 4;
        let pos_embed_offset = Self::align_up(grid_thw_offset + grid_thw_bytes);
        let pos_embed_bytes = if include_pos_embed {
            total_patches * VIT_HIDDEN_SIZE * 4
        } else {
            0
        };
        let total_bytes = Self::align_up(pos_embed_offset + pos_embed_bytes);
        Self {
            patches_offset,
            patches_bytes,
            cos_offset,
            cos_bytes,
            sin_offset,
            sin_bytes,
            cu_seqlens_offset,
            cu_seqlens_bytes,
            grid_thw_offset,
            grid_thw_bytes,
            pos_embed_offset,
            pos_embed_bytes,
            total_bytes,
        }
    }
}

pub fn pack_vit_inputs_into(
    layout: &VitPackedInputLayout,
    images: &[&PreprocessedImage],
    cu_seqlens: &[i32],
    pos_embed: Option<&[f32]>,
    dst: &mut [u8],
) {
    assert!(
        dst.len() >= layout.total_bytes,
        "staging buffer len {} < required {}",
        dst.len(),
        layout.total_bytes
    );

    #[inline]
    fn f32_bytes(values: &[f32]) -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
        }
    }

    #[inline]
    fn i32_bytes(values: &[i32]) -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
        }
    }

    let mut p_cursor = layout.patches_offset;
    let mut c_cursor = layout.cos_offset;
    let mut s_cursor = layout.sin_offset;
    let mut g_cursor = layout.grid_thw_offset;
    for img in images {
        let pb = f32_bytes(&img.patches_f32);
        dst[p_cursor..p_cursor + pb.len()].copy_from_slice(pb);
        p_cursor += pb.len();

        let cb = f32_bytes(&img.rope_cos);
        dst[c_cursor..c_cursor + cb.len()].copy_from_slice(cb);
        c_cursor += cb.len();

        let sb = f32_bytes(&img.rope_sin);
        dst[s_cursor..s_cursor + sb.len()].copy_from_slice(sb);
        s_cursor += sb.len();

        let grid = [
            img.grid_thw.0 as i32,
            img.grid_thw.1 as i32,
            img.grid_thw.2 as i32,
        ];
        let gb = i32_bytes(&grid);
        dst[g_cursor..g_cursor + gb.len()].copy_from_slice(gb);
        g_cursor += gb.len();
    }
    debug_assert_eq!(p_cursor - layout.patches_offset, layout.patches_bytes);
    debug_assert_eq!(c_cursor - layout.cos_offset, layout.cos_bytes);
    debug_assert_eq!(s_cursor - layout.sin_offset, layout.sin_bytes);
    debug_assert_eq!(g_cursor - layout.grid_thw_offset, layout.grid_thw_bytes);

    let cu_b = i32_bytes(cu_seqlens);
    debug_assert_eq!(cu_b.len(), layout.cu_seqlens_bytes);
    dst[layout.cu_seqlens_offset..layout.cu_seqlens_offset + cu_b.len()].copy_from_slice(cu_b);

    if layout.pos_embed_bytes > 0 {
        let pos = pos_embed.expect("pos_embed required when layout.pos_embed_bytes > 0");
        let pos_b = f32_bytes(pos);
        debug_assert_eq!(pos_b.len(), layout.pos_embed_bytes);
        dst[layout.pos_embed_offset..layout.pos_embed_offset + pos_b.len()].copy_from_slice(pos_b);
    }
}

#[cfg(feature = "cuda")]
pub use cuda_vit::{V9VitFastKernels, VisionEncoderGpu};

pub fn quantize_bf16_to_fp8_e4m3_per_tensor(bf16_words: &[u16]) -> (Vec<u8>, f32) {
    let mut absmax = 0.0f32;
    for &w in bf16_words {
        let v = f32::from_bits(u32::from(w) << 16).abs();
        if v.is_finite() && v > absmax {
            absmax = v;
        }
    }
    let scale = (absmax / qwen4_weights::FP8_E4M3_MAX).max(1e-12);
    let inv_scale = 1.0 / scale;
    let mut out = Vec::with_capacity(bf16_words.len());
    for &w in bf16_words {
        let v = f32::from_bits(u32::from(w) << 16) * inv_scale;
        out.push(qwen4_weights::f32_to_fp8_e4m3(v));
    }
    (out, scale)
}

#[inline]
pub fn vit_fp8_gemm_shape_supported(m: i32, n: i32, k: i32) -> bool {
    m > 0 && n > 0 && k > 0 && m % 16 == 0 && n % 16 == 0 && k % 16 == 0
}

#[cfg(any(feature = "cuda", test))]
struct VitFp8Slot {
    data: usize,
    elems: usize,
    scale: usize,
}

#[cfg(any(feature = "cuda", test))]
impl VitFp8Slot {
    fn end(&self) -> usize {
        self.scale + 256
    }
}

#[cfg(any(feature = "cuda", test))]
fn vit_fp8_slots(depth: usize) -> Option<Vec<VitFp8Slot>> {
    if !(1..=VIT_DEPTH).contains(&depth) {
        return None;
    }
    let hidden = VIT_HIDDEN_SIZE;
    let merged = hidden * VIT_SPATIAL_MERGE_SIZE * VIT_SPATIAL_MERGE_SIZE;
    let block = [
        3 * hidden * hidden,
        hidden * hidden,
        VIT_INTERMEDIATE_SIZE * hidden,
        hidden * VIT_INTERMEDIATE_SIZE,
    ];
    let mut data = 0;
    let sizes = std::iter::repeat_n(block, depth)
        .flatten()
        .chain([merged * merged, VIT_OUT_HIDDEN_SIZE * merged]);
    Some(sizes.map(|elems| {
        let slot = VitFp8Slot { data, elems, scale: (data + elems).next_multiple_of(256) };
        data = slot.end();
        slot
    }).collect())
}

#[cfg(any(feature = "cuda", test))]
fn first_vit_fp8_block(profile: &qwen4_core::HardwareProfile) -> usize {
    if profile.sm_count == qwen4_core::RTX_PRO_6000_SM_COUNT
        && profile.target_arch == "sm_120a"
        && !profile.unified_memory
    {
        3
    } else {
        0
    }
}

#[cfg(any(feature = "cuda", test))]
fn use_vit_dynamic_fp8(first_block: Option<usize>) -> bool {
    first_block == Some(0)
}

#[cfg(any(feature = "cuda", test))]
fn reserve_vit_fp8_arena<T>(
    profile: &qwen4_core::HardwareProfile,
    bytes: usize,
    allocate: impl FnOnce(usize) -> Option<T>,
) -> Option<T> {
    if first_vit_fp8_block(profile) == 0 {
        return None;
    }
    allocate(bytes)
}

#[cfg(any(feature = "cuda", test))]
fn run_vit_fp8_uploads<T, E>(
    uploads: &[T],
    launch: impl FnMut(&T) -> Result<(), E>,
    wait: impl FnOnce() -> Result<(), E>,
) -> Result<(), E> {
    uploads.iter().try_for_each(launch).and(wait())
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn vit_prewarm_bytes(max_patches: usize, full_grid: bool) -> Option<usize> {
    if max_patches == 0 {
        return Some(0);
    }
    if max_patches > usize::from(u16::MAX) {
        return None;
    }
    if full_grid {
        let frames = max_patches.div_ceil(VIT_SPATIAL_MERGE_SIZE * VIT_SPATIAL_MERGE_SIZE);
        Some(VitPackedInputLayout::compute(max_patches, frames + 1, frames, false).total_bytes)
    } else {
        Some(max_patches * (VIT_PATCH_DIM * 4 + 256) + 64 * 1024)
    }
}

#[cfg(any(feature = "cuda", test))]
fn take_vit_reservation<T>(
    existing: &mut Option<T>,
    reserved: Option<T>,
    bytes: usize,
    capacity: impl Fn(&T) -> usize,
) {
    if existing.as_ref().is_none_or(|b| capacity(b) < bytes)
        && let Some(buffer) = reserved.filter(|b| capacity(b) >= bytes)
    {
        *existing = Some(buffer);
    }
}

#[cfg(any(feature = "cuda", test))]
fn device_patch_bytes(height: usize, width: usize) -> Option<usize> {
    height
        .checked_mul(width)?
        .checked_mul(VIT_PATCH_DIM * size_of::<f32>())
        .filter(|&n| n != 0)
}

#[cfg(feature = "cuda")]
mod cuda_vit {
    use std::collections::{BTreeMap, BTreeSet, HashMap};
    use std::ffi::{CString, c_char, c_int, c_void};
    use std::fs::File;
    use std::io::{Read, Seek, SeekFrom};
    use std::path::{Path, PathBuf};
    use std::ptr;
    use std::sync::{Arc, Mutex};

    use anyhow::{Context, bail};
    use qwen4_kernels::backend::{CudaEvent, CudaStream, HostNumaVmmBuffer, PinnedHostBuffer};
    use qwen4_kernels::{ComputeBackend, CudaBackend, CudaFunction, DeviceBuffer, PtxModule};
    use qwen4_weights::FlatImageHeader;
    use serde::Deserialize;

    use super::{
        PreprocessedImage, VIT_DEPTH, VIT_HIDDEN_SIZE, VIT_INTERMEDIATE_SIZE, VIT_NUM_POS_EMBED,
        VIT_OUT_HIDDEN_SIZE, VIT_PATCH_DIM, VIT_ROPE_HALF_DIM, VIT_SPATIAL_MERGE_SIZE,
        VitPackedInputLayout, compute_img_patch_offsets,
        pack_vit_inputs_into, vit_bias_gelu_bf16_grid, vit_tc_attn_grid,
    };

    const VIT_QKV_DIM: usize = VIT_HIDDEN_SIZE * 3;
    const VIT_MERGER_HIDDEN_SIZE: usize =
        VIT_HIDDEN_SIZE * VIT_SPATIAL_MERGE_SIZE * VIT_SPATIAL_MERGE_SIZE;
    const VIT_LAYER_NORM_EPS: f32 = 1e-6;
    const CUDA_MAX_GRID_Y: usize = 65_535;

    type CublasSetStreamFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
    type CublasGemmExFn = unsafe extern "C" fn(
        *mut c_void,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *const c_void,
        *const c_void,
        c_int,
        c_int,
        *const c_void,
        c_int,
        c_int,
        *const c_void,
        *mut c_void,
        c_int,
        c_int,
        c_int,
        c_int,
    ) -> c_int;
    type CublasDestroyFn = unsafe extern "C" fn(*mut c_void) -> c_int;

    type CreateMatmulDescFn = unsafe extern "C" fn(*mut *mut c_void, c_int, c_int) -> c_int;
    type SetMatmulDescAttrFn = unsafe extern "C" fn(*mut c_void, c_int, *const c_void, usize) -> c_int;
    type CreateMatrixLayoutFn = unsafe extern "C" fn(*mut *mut c_void, c_int, u64, u64, i64) -> c_int;
    type VisionMatmulFn = unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        *const c_void,
        *const c_void,
        *mut c_void,
        *const c_void,
        *mut c_void,
        *const c_void,
        *const c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *const c_void,
        *mut c_void,
        usize,
        *mut c_void,
    ) -> c_int;

    struct CublasLtFp8VisionGemm {
        lib: *mut c_void,
        handle: *mut c_void,
        workspace: DeviceBuffer,
        create_matmul_desc: CreateMatmulDescFn,
        destroy_matmul_desc: CublasDestroyFn,
        set_matmul_desc_attr: SetMatmulDescAttrFn,
        create_matrix_layout: CreateMatrixLayoutFn,
        destroy_matrix_layout: CublasDestroyFn,
        matmul: VisionMatmulFn,
        destroy_handle: unsafe extern "C" fn(*mut c_void) -> c_int,
    }

    unsafe impl Send for CublasLtFp8VisionGemm {}
    unsafe impl Sync for CublasLtFp8VisionGemm {}

    impl CublasLtFp8VisionGemm {
        fn try_new(backend: &CudaBackend) -> Option<Self> {
            unsafe extern "C" {
                fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
                fn dlclose(handle: *mut c_void) -> c_int;
            }
            let mut lib = ptr::null_mut();
            for cand in ["libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"] {
                let Ok(c) = CString::new(cand) else {
                    continue;
                };
                lib = unsafe { dlopen(c.as_ptr(), 1) };
                if !lib.is_null() {
                    break;
                }
            }
            if lib.is_null() {
                return None;
            }
            let load = |name: &str| CublasVisionGemm::load_sym(lib, name).ok();
            let (
                Some(p_create),
                Some(p_destroy),
                Some(p_desc_create),
                Some(p_desc_destroy),
                Some(p_desc_attr),
                Some(p_lay_create),
                Some(p_lay_destroy),
                Some(p_matmul),
            ) = (
                load("cublasLtCreate"),
                load("cublasLtDestroy"),
                load("cublasLtMatmulDescCreate"),
                load("cublasLtMatmulDescDestroy"),
                load("cublasLtMatmulDescSetAttribute"),
                load("cublasLtMatrixLayoutCreate"),
                load("cublasLtMatrixLayoutDestroy"),
                load("cublasLtMatmul"),
            )
            else {
                unsafe {
                    let _ = dlclose(lib);
                }
                return None;
            };
            let workspace = match backend.alloc_device_bytes_raw(32 * 1024 * 1024) {
                Ok(ws) => ws,
                Err(_) => {
                    unsafe {
                        let _ = dlclose(lib);
                    }
                    return None;
                }
            };
            unsafe {
                let create: unsafe extern "C" fn(*mut *mut c_void) -> c_int =
                    std::mem::transmute(p_create);
                let destroy_handle: unsafe extern "C" fn(*mut c_void) -> c_int =
                    std::mem::transmute(p_destroy);
                let mut handle = ptr::null_mut();
                if create(&mut handle) != 0 || handle.is_null() {
                    let _ = dlclose(lib);
                    return None;
                }
                Some(Self {
                    lib,
                    handle,
                    workspace,
                    create_matmul_desc: std::mem::transmute::<*mut c_void, CreateMatmulDescFn>(p_desc_create),
                    destroy_matmul_desc: std::mem::transmute::<*mut c_void, CublasDestroyFn>(p_desc_destroy),
                    set_matmul_desc_attr: std::mem::transmute::<*mut c_void, SetMatmulDescAttrFn>(p_desc_attr),
                    create_matrix_layout: std::mem::transmute::<*mut c_void, CreateMatrixLayoutFn>(p_lay_create),
                    destroy_matrix_layout: std::mem::transmute::<*mut c_void, CublasDestroyFn>(p_lay_destroy),
                    matmul: std::mem::transmute::<*mut c_void, VisionMatmulFn>(p_matmul),
                    destroy_handle,
                })
            }
        }

        fn gemm_fp8(
            &self,
            stream: *mut c_void,
            w_fp8: (u64, u64),
            x_fp8: (u64, u64),
            y_ptr: u64,
            out_cuda_type: c_int,
            dims: (i32, i32, i32),
        ) -> anyhow::Result<()> {
            const CUBLAS_OP_N: c_int = 0;
            const CUBLAS_OP_T: c_int = 1;
            const CUDA_R_32F: c_int = 0;
            const CUDA_R_8F_E4M3: c_int = 28;
            const CUBLAS_COMPUTE_32F: c_int = 68;
            const CUBLASLT_MATMUL_DESC_TRANSA: c_int = 3;
            const CUBLASLT_MATMUL_DESC_TRANSB: c_int = 4;
            const CUBLASLT_MATMUL_DESC_A_SCALE_POINTER: c_int = 17;
            const CUBLASLT_MATMUL_DESC_B_SCALE_POINTER: c_int = 18;
            const CUBLASLT_MATMUL_DESC_FAST_ACCUM: c_int = 25;

            let (m, n, k) = dims;
            let (w_ptr, w_scale_ptr) = w_fp8;
            let (x_ptr, x_scale_ptr) = x_fp8;
            let mut desc = ptr::null_mut();
            let mut a_lay = ptr::null_mut();
            let mut b_lay = ptr::null_mut();
            let mut c_lay = ptr::null_mut();
            let op_t = CUBLAS_OP_T;
            let op_n = CUBLAS_OP_N;
            let fast_accum: i8 = 1;
            let a_scale = w_scale_ptr as *const c_void;
            let b_scale = x_scale_ptr as *const c_void;
            let alpha: f32 = 1.0;
            let beta: f32 = 0.0;

            let res: anyhow::Result<()> = (|| unsafe {
                if (self.create_matmul_desc)(&mut desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != 0 {
                    bail!("cublasLtMatmulDescCreate failed");
                }
                if (self.set_matmul_desc_attr)(
                    desc,
                    CUBLASLT_MATMUL_DESC_TRANSA,
                    ptr::from_ref(&op_t).cast(),
                    std::mem::size_of::<c_int>(),
                ) != 0
                    || (self.set_matmul_desc_attr)(
                        desc,
                        CUBLASLT_MATMUL_DESC_TRANSB,
                        ptr::from_ref(&op_n).cast(),
                        std::mem::size_of::<c_int>(),
                    ) != 0
                    || (self.set_matmul_desc_attr)(
                        desc,
                        CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                        ptr::from_ref(&a_scale).cast(),
                        std::mem::size_of::<*const c_void>(),
                    ) != 0
                    || (self.set_matmul_desc_attr)(
                        desc,
                        CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                        ptr::from_ref(&b_scale).cast(),
                        std::mem::size_of::<*const c_void>(),
                    ) != 0
                    || (self.set_matmul_desc_attr)(
                        desc,
                        CUBLASLT_MATMUL_DESC_FAST_ACCUM,
                        ptr::from_ref(&fast_accum).cast(),
                        std::mem::size_of::<i8>(),
                    ) != 0
                {
                    bail!("cublasLtMatmulDescSetAttribute(FP8) failed");
                }
                if (self.create_matrix_layout)(&mut a_lay, CUDA_R_8F_E4M3, k as u64, m as u64, k as i64) != 0
                    || (self.create_matrix_layout)(&mut b_lay, CUDA_R_8F_E4M3, k as u64, n as u64, k as i64) != 0
                    || (self.create_matrix_layout)(&mut c_lay, out_cuda_type, m as u64, n as u64, m as i64) != 0
                {
                    bail!("cublasLtMatrixLayoutCreate(FP8) failed");
                }
                let st = (self.matmul)(
                    self.handle,
                    desc,
                    ptr::from_ref(&alpha).cast(),
                    w_ptr as *const c_void,
                    a_lay,
                    x_ptr as *const c_void,
                    b_lay,
                    ptr::from_ref(&beta).cast(),
                    y_ptr as *const c_void,
                    c_lay,
                    y_ptr as *mut c_void,
                    c_lay,
                    ptr::null(),
                    self.workspace.device_ptr() as *mut c_void,
                    self.workspace.bytes(),
                    stream,
                );
                if st != 0 {
                    bail!("cublasLtMatmul(FP8 {m}x{n}x{k}) failed with status {st}");
                }
                Ok(())
            })();

            unsafe {
                if !c_lay.is_null() {
                    let _ = (self.destroy_matrix_layout)(c_lay);
                }
                if !b_lay.is_null() {
                    let _ = (self.destroy_matrix_layout)(b_lay);
                }
                if !a_lay.is_null() {
                    let _ = (self.destroy_matrix_layout)(a_lay);
                }
                if !desc.is_null() {
                    let _ = (self.destroy_matmul_desc)(desc);
                }
            }
            res
        }
    }

    impl Drop for CublasLtFp8VisionGemm {
        fn drop(&mut self) {
            unsafe extern "C" {
                fn dlclose(handle: *mut c_void) -> c_int;
            }
            unsafe {
                if !self.handle.is_null() {
                    let _ = (self.destroy_handle)(self.handle);
                }
                if !self.lib.is_null() {
                    let _ = dlclose(self.lib);
                }
            }
        }
    }

    struct VitFp8Weight {
        data: VitWeightBuf,
        scale: VitWeightBuf,
    }

    struct VitFp8BlockWeights {
        qkv_w: VitFp8Weight,
        proj_w: VitFp8Weight,
        fc1_w: VitFp8Weight,
        fc2_w: VitFp8Weight,
    }

    struct VitFp8Pack {
        lt: CublasLtFp8VisionGemm,
        first_block: usize,
        blocks: Vec<VitFp8BlockWeights>,
        merger_fc1_w: VitFp8Weight,
        merger_fc2_w: VitFp8Weight,
        _arena: Option<DeviceBuffer>,
    }

    struct CublasVisionGemm {
        lib: *mut c_void,
        handle: *mut c_void,
        owns_handle: bool,
        set_stream: CublasSetStreamFn,
        gemm_ex: CublasGemmExFn,
        destroy: Option<CublasDestroyFn>,
    }

    unsafe impl Send for CublasVisionGemm {}
    unsafe impl Sync for CublasVisionGemm {}

    impl CublasVisionGemm {
        fn load_sym(lib: *mut c_void, name: &str) -> anyhow::Result<*mut c_void> {
            unsafe extern "C" {
                fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
            }
            let c = CString::new(name).context("invalid symbol name")?;
            let p = unsafe { dlsym(lib, c.as_ptr()) };
            if p.is_null() {
                bail!("missing cuBLAS symbol `{name}`");
            }
            Ok(p)
        }

        fn new(stream: *mut c_void) -> anyhow::Result<Self> {
            unsafe extern "C" {
                fn dlclose(handle: *mut c_void) -> c_int;
            }
            let lib = crate::open_cublas().context("failed to load cuBLAS for vision")?;
            let init_res: anyhow::Result<Self> = (|| {
                let p_create = Self::load_sym(lib, "cublasCreate_v2")?;
                let p_set_stream = Self::load_sym(lib, "cublasSetStream_v2")?;
                let p_gemm_ex = Self::load_sym(lib, "cublasGemmEx")?;
                let p_destroy = Self::load_sym(lib, "cublasDestroy_v2")?;

                unsafe {
                    let create: unsafe extern "C" fn(*mut *mut c_void) -> c_int =
                        std::mem::transmute(p_create);
                    let set_stream: CublasSetStreamFn = std::mem::transmute(p_set_stream);
                    let gemm_ex: CublasGemmExFn = std::mem::transmute(p_gemm_ex);
                    let destroy: CublasDestroyFn = std::mem::transmute(p_destroy);

                    let mut handle = ptr::null_mut();
                    let status = create(&mut handle);
                    if status != 0 {
                        bail!("cublasCreate_v2 failed with status {status}");
                    }
                    let stream_status = set_stream(handle, stream);
                    if stream_status != 0 {
                        let _ = destroy(handle);
                        bail!("cublasSetStream_v2 failed with status {stream_status}");
                    }
                    Ok(Self {
                        lib,
                        handle,
                        owns_handle: true,
                        set_stream,
                        gemm_ex,
                        destroy: Some(destroy),
                    })
                }
            })();

            if init_res.is_err() {
                unsafe {
                    let _ = dlclose(lib);
                }
            }
            init_res
        }

        fn from_shared_handle(handle: *mut c_void, stream: *mut c_void) -> anyhow::Result<Self> {
            unsafe extern "C" {
                fn dlclose(handle: *mut c_void) -> c_int;
            }
            if handle.is_null() {
                bail!("shared cublasHandle_t must not be null");
            }
            let lib = crate::open_cublas().context("failed to load shared cuBLAS for vision")?;
            let init_res: anyhow::Result<Self> = (|| {
                let p_set_stream = Self::load_sym(lib, "cublasSetStream_v2")?;
                let p_gemm_ex = Self::load_sym(lib, "cublasGemmEx")?;
                unsafe {
                    let set_stream: CublasSetStreamFn = std::mem::transmute(p_set_stream);
                    let gemm_ex: CublasGemmExFn = std::mem::transmute(p_gemm_ex);
                    let stream_status = set_stream(handle, stream);
                    if stream_status != 0 {
                        bail!("cublasSetStream_v2 failed with status {stream_status}");
                    }
                    Ok(Self {
                        lib,
                        handle,
                        owns_handle: false,
                        set_stream,
                        gemm_ex,
                        destroy: None,
                    })
                }
            })();
            if init_res.is_err() {
                unsafe {
                    let _ = dlclose(lib);
                }
            }
            init_res
        }

        fn bind_stream(&self, stream: *mut c_void) -> anyhow::Result<()> {
            let status = unsafe { (self.set_stream)(self.handle, stream) };
            if status != 0 {
                bail!("cublasSetStream_v2 failed with status {status}");
            }
            Ok(())
        }

        fn gemm_bf16_f32(
            &self,
            w_bf16: u64,
            x_bf16: u64,
            y_f32: u64,
            dims: (i32, i32, i32),
        ) -> anyhow::Result<()> {
            const CUBLAS_OP_N: c_int = 0;
            const CUBLAS_OP_T: c_int = 1;
            const CUDA_R_32F: c_int = 0;
            const CUDA_R_16BF: c_int = 14;
            const CUBLAS_COMPUTE_32F: c_int = 68;
            const CUBLAS_GEMM_DEFAULT_TENSOR_OP: c_int = 99;

            let (n_out, m, k) = dims;
            let alpha: f32 = 1.0;
            let beta: f32 = 0.0;
            let status = unsafe {
                (self.gemm_ex)(
                    self.handle,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    n_out,
                    m,
                    k,
                    ptr::from_ref(&alpha).cast(),
                    w_bf16 as *const c_void,
                    CUDA_R_16BF,
                    k,
                    x_bf16 as *const c_void,
                    CUDA_R_16BF,
                    k,
                    ptr::from_ref(&beta).cast(),
                    y_f32 as *mut c_void,
                    CUDA_R_32F,
                    n_out,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                )
            };
            if status != 0 {
                bail!("cublasGemmEx(n={n_out}, m={m}, k={k}) failed with status {status}");
            }
            Ok(())
        }

        fn gemm_bf16_bf16(
            &self,
            w_bf16: u64,
            x_bf16: u64,
            y_bf16: u64,
            dims: (i32, i32, i32),
        ) -> anyhow::Result<()> {
            const CUBLAS_OP_N: c_int = 0;
            const CUBLAS_OP_T: c_int = 1;
            const CUDA_R_16BF: c_int = 14;
            const CUBLAS_COMPUTE_32F: c_int = 68;
            const CUBLAS_GEMM_DEFAULT_TENSOR_OP: c_int = 99;

            let (n_out, m, k) = dims;
            let alpha: f32 = 1.0;
            let beta: f32 = 0.0;
            let status = unsafe {
                (self.gemm_ex)(
                    self.handle,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    n_out,
                    m,
                    k,
                    ptr::from_ref(&alpha).cast(),
                    w_bf16 as *const c_void,
                    CUDA_R_16BF,
                    k,
                    x_bf16 as *const c_void,
                    CUDA_R_16BF,
                    k,
                    ptr::from_ref(&beta).cast(),
                    y_bf16 as *mut c_void,
                    CUDA_R_16BF,
                    n_out,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                )
            };
            if status != 0 {
                bail!(
                    "cublasGemmEx(BF16->BF16 n={n_out}, m={m}, k={k}) failed with status {status}"
                );
            }
            Ok(())
        }
    }

    impl Drop for CublasVisionGemm {
        fn drop(&mut self) {
            unsafe extern "C" {
                fn dlclose(handle: *mut c_void) -> c_int;
            }
            unsafe {
                if self.owns_handle
                    && !self.handle.is_null()
                    && let Some(destroy) = self.destroy
                {
                    let _ = destroy(self.handle);
                }
                if !self.lib.is_null() {
                    let _ = dlclose(self.lib);
                }
            }
        }
    }

    #[derive(Debug, Deserialize)]
    struct IndexFile {
        weight_map: BTreeMap<String, String>,
    }

    #[derive(Debug, Deserialize)]
    struct RawTensorMeta {
        dtype: String,
        data_offsets: [usize; 2],
    }

    struct VisualShardEntry {
        shard_path: PathBuf,
        file_offset: u64,
        byte_len: usize,
        dtype: String,
    }

    enum VitWeightBuf {
        Owned(DeviceBuffer),
        View(u64),
    }

    impl VitWeightBuf {
        #[inline]
        fn device_ptr(&self) -> u64 {
            match self {
                Self::Owned(buf) => buf.device_ptr(),
                Self::View(ptr) => *ptr,
            }
        }
    }

    struct VitBlockWeights {
        norm1_w: VitWeightBuf,
        norm1_b: VitWeightBuf,
        norm2_w: VitWeightBuf,
        norm2_b: VitWeightBuf,
        qkv_w: VitWeightBuf,
        qkv_b: VitWeightBuf,
        proj_w: VitWeightBuf,
        proj_b: VitWeightBuf,
        fc1_w: VitWeightBuf,
        fc1_b: VitWeightBuf,
        fc2_w: VitWeightBuf,
        fc2_b: VitWeightBuf,
    }

    struct VitMergerWeights {
        norm_w: VitWeightBuf,
        norm_b: VitWeightBuf,
        fc1_w: VitWeightBuf,
        fc1_b: VitWeightBuf,
        fc2_w: VitWeightBuf,
        fc2_b: VitWeightBuf,
    }

    pub struct V9VitFastKernels {
        pub vit_pos_embed_interp_bf16_sm120: Option<CudaFunction>,
        pub vit_residual_add_ln_bf16_sm120: Option<CudaFunction>,
        pub vit_bias_gelu_bf16_sm120: Option<CudaFunction>,
        pub vit_2d_rope_attn_tc_bf16_sm120: Option<CudaFunction>,
        pub vit_gemm_fp8_tc_v34_sm120: Option<CudaFunction>,
    }

    impl V9VitFastKernels {
        pub fn from_module(module: &PtxModule) -> Self {
            Self {
                vit_pos_embed_interp_bf16_sm120: module
                    .get_function("vit_pos_embed_interp_bf16_sm120")
                    .ok(),
                vit_residual_add_ln_bf16_sm120: module
                    .get_function("vit_residual_add_ln_bf16_sm120")
                    .ok(),
                vit_bias_gelu_bf16_sm120: module.get_function("vit_bias_gelu_bf16_sm120").ok(),
                vit_2d_rope_attn_tc_bf16_sm120: module
                    .get_function("vit_2d_rope_attn_tc_bf16_sm120")
                    .ok(),
                vit_gemm_fp8_tc_v34_sm120: module
                    .get_function("vit_gemm_fp8_tc_v34_sm120")
                    .ok(),
            }
        }

        pub fn is_complete(&self) -> bool {
            self.vit_pos_embed_interp_bf16_sm120.is_some()
                && self.vit_residual_add_ln_bf16_sm120.is_some()
                && self.vit_bias_gelu_bf16_sm120.is_some()
                && self.vit_2d_rope_attn_tc_bf16_sm120.is_some()
        }
    }

    #[repr(C)]
    struct NvJpegImage {
        channel: [*mut u8; 4],
        pitch: [usize; 4],
    }

    type FnNvJpegCreateSimple = unsafe extern "C" fn(*mut *mut c_void) -> i32;
    type FnNvJpegDestroy = unsafe extern "C" fn(*mut c_void) -> i32;
    type FnNvJpegJpegStateCreate = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32;
    type FnNvJpegJpegStateDestroy = unsafe extern "C" fn(*mut c_void) -> i32;
    type FnNvJpegGetImageInfo = unsafe extern "C" fn(
        *mut c_void,
        *const u8,
        usize,
        *mut i32,
        *mut i32,
        *mut i32,
        *mut i32,
    ) -> i32;
    type FnNvJpegDecode = unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        *const u8,
        usize,
        i32,
        *mut NvJpegImage,
        *mut c_void,
    ) -> i32;

    const NVJPEG_OUTPUT_RGBI: i32 = 5;

    struct NvJpegInner {
        _lib: *mut c_void,
        handle: *mut c_void,
        state: *mut c_void,
        destroy: FnNvJpegDestroy,
        state_destroy: FnNvJpegJpegStateDestroy,
        get_image_info: FnNvJpegGetImageInfo,
        decode: FnNvJpegDecode,
    }

    unsafe impl Send for NvJpegInner {}

    impl Drop for NvJpegInner {
        fn drop(&mut self) {
            unsafe {
                if !self.state.is_null() {
                    let _ = (self.state_destroy)(self.state);
                }
                if !self.handle.is_null() {
                    let _ = (self.destroy)(self.handle);
                }
            }
        }
    }

    struct NvJpegHardwareDecoder {
        inner: Mutex<NvJpegInner>,
    }

    impl NvJpegHardwareDecoder {
        fn try_load() -> Option<Self> {
            let candidates = [
                c"libnvjpeg.so",
                c"libnvjpeg.so.13",
                c"libnvjpeg.so.12",
            ];
            let mut lib: *mut c_void = std::ptr::null_mut();
            for name in candidates {
                let h = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
                if !h.is_null() {
                    lib = h;
                    break;
                }
            }
            if lib.is_null() {
                return None;
            }
            let sym = |name: &std::ffi::CStr| -> Option<*mut c_void> {
                let p = unsafe { libc::dlsym(lib, name.as_ptr()) };
                (!p.is_null()).then_some(p)
            };
            let p_create = sym(c"nvjpegCreateSimple")?;
            let p_destroy = sym(c"nvjpegDestroy")?;
            let p_st_create = sym(c"nvjpegJpegStateCreate")?;
            let p_st_destroy = sym(c"nvjpegJpegStateDestroy")?;
            let p_info = sym(c"nvjpegGetImageInfo")?;
            let p_decode = sym(c"nvjpegDecode")?;
            unsafe {
                let create: FnNvJpegCreateSimple = std::mem::transmute(p_create);
                let destroy: FnNvJpegDestroy = std::mem::transmute(p_destroy);
                let st_create: FnNvJpegJpegStateCreate = std::mem::transmute(p_st_create);
                let state_destroy: FnNvJpegJpegStateDestroy = std::mem::transmute(p_st_destroy);
                let get_image_info: FnNvJpegGetImageInfo = std::mem::transmute(p_info);
                let decode: FnNvJpegDecode = std::mem::transmute(p_decode);
                let mut handle: *mut c_void = std::ptr::null_mut();
                if create(&mut handle) != 0 || handle.is_null() {
                    return None;
                }
                let mut state: *mut c_void = std::ptr::null_mut();
                if st_create(handle, &mut state) != 0 || state.is_null() {
                    let _ = destroy(handle);
                    return None;
                }
                Some(Self {
                    inner: Mutex::new(NvJpegInner {
                        _lib: lib,
                        handle,
                        state,
                        destroy,
                        state_destroy,
                        get_image_info,
                        decode,
                    }),
                })
            }
        }

        fn decode_jpeg_to_vram(
            &self,
            backend: &CudaBackend,
            jpeg_bytes: &[u8],
            stream: *mut c_void,
        ) -> anyhow::Result<Option<(DeviceBuffer, u32, u32)>> {
            if !super::is_jpeg_bytes(jpeg_bytes) {
                return Ok(None);
            }
            let guard = self.inner.lock().map_err(|_| anyhow::anyhow!("nvjpeg mutex poisoned"))?;
            let mut n_components = 0i32;
            let mut subsampling = 0i32;
            let mut widths = [0i32; 4];
            let mut heights = [0i32; 4];
            let info_st = unsafe {
                (guard.get_image_info)(
                    guard.handle,
                    jpeg_bytes.as_ptr(),
                    jpeg_bytes.len(),
                    &mut n_components,
                    &mut subsampling,
                    widths.as_mut_ptr(),
                    heights.as_mut_ptr(),
                )
            };
            if info_st != 0 || widths[0] <= 0 || heights[0] <= 0 {
                return Ok(None);
            }
            let src_w = widths[0] as u32;
            let src_h = heights[0] as u32;
            let pitch = (src_w as usize).saturating_mul(3);
            let rgb_bytes = (src_h as usize).saturating_mul(pitch);
            let dev_rgb = backend
                .alloc_device_bytes_raw(rgb_bytes)
                .context("alloc nvJPEG VRAM RGB buffer")?;
            let mut dst_img = NvJpegImage {
                channel: [
                    dev_rgb.device_ptr() as *mut u8,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ],
                pitch: [pitch, 0, 0, 0],
            };
            let dec_st = unsafe {
                (guard.decode)(
                    guard.handle,
                    guard.state,
                    jpeg_bytes.as_ptr(),
                    jpeg_bytes.len(),
                    NVJPEG_OUTPUT_RGBI,
                    &mut dst_img,
                    stream,
                )
            };
            if dec_st != 0 {
                return Ok(None);
            }
            Ok(Some((dev_rgb, src_h, src_w)))
        }
    }

    struct VitKernels {
        _module: Arc<PtxModule>,
        f32_to_bf16_vec: CudaFunction,
        vit_add_bias_residual_f32: CudaFunction,
        vit_bf16_absmax_scale_f32: Option<CudaFunction>,
        vit_bf16_to_fp8_e4m3_tensor: Option<CudaFunction>,
        vit_resize_norm_patchify_rgb_v35_sm120: Option<CudaFunction>,
        v9: V9VitFastKernels,
    }

    impl VitKernels {
        fn from_module(module: Arc<PtxModule>) -> anyhow::Result<Self> {
            let v9 = V9VitFastKernels::from_module(&module);
            Ok(Self {
                f32_to_bf16_vec: module.get_function("f32_to_bf16_vec")?,
                vit_add_bias_residual_f32: module.get_function("vit_add_bias_residual_f32")?,
                vit_bf16_absmax_scale_f32: module
                    .get_function("vit_bf16_absmax_scale_f32")
                    .ok(),
                vit_bf16_to_fp8_e4m3_tensor: module
                    .get_function("vit_bf16_to_fp8_e4m3_tensor")
                    .ok(),
                vit_resize_norm_patchify_rgb_v35_sm120: module
                    .get_function("vit_resize_norm_patchify_rgb_v35_sm120")
                    .ok(),
                v9,
                _module: module,
            })
        }

        fn load(backend: &CudaBackend, cubin_path: &Path) -> anyhow::Result<Self> {
            let cubin_bytes = std::fs::read(cubin_path)
                .with_context(|| format!("failed to read cubin at {}", cubin_path.display()))?;
            let module = Arc::new(backend.load_cubin_module(&cubin_bytes)?);
            Self::from_module(module)
        }
    }

    #[derive(Default)]
    struct VitScratchBuffers {
        uma_packed_in: [Option<HostNumaVmmBuffer>; 2],
        uma_slot_events: [Option<CudaEvent>; 2],
        uma_slot_in_flight: [bool; 2],
        uma_slot_idx: usize,
        h_pinned_in: Option<PinnedHostBuffer>,
        d_packed_in: Option<DeviceBuffer>,
        d_img_patch_offsets: Option<DeviceBuffer>,
        h2d_stream: Option<CudaStream>,
        h2d_done_event: Option<CudaEvent>,
        compute_done_event: Option<CudaEvent>,
        h2d_in_flight: bool,
        d_norm: Option<DeviceBuffer>,
        d_bf16: Option<DeviceBuffer>,
        d_act_fp8: Option<DeviceBuffer>,
        d_act_scale: Option<DeviceBuffer>,
        d_x: Option<DeviceBuffer>,
        d_qkv_or_mlp: Option<DeviceBuffer>,
        d_attn_or_proj: Option<DeviceBuffer>,
        d_out: Option<DeviceBuffer>,
    }

    type PatchGeometry = ((usize, usize, usize), usize, usize);

    pub struct VisionEncoderGpu {
        pos_embed_bf16: VitWeightBuf,
        patch_embed_w: VitWeightBuf,
        patch_embed_b: VitWeightBuf,
        blocks: Vec<VitBlockWeights>,
        merger: VitMergerWeights,
        fp8: Option<VitFp8Pack>,
        kernels: VitKernels,
        nvjpeg: Option<NvJpegHardwareDecoder>,
        cublas: CublasVisionGemm,
        scratch: Mutex<VitScratchBuffers>,
    }

    impl VisionEncoderGpu {
        pub fn from_flat_weights(
            backend: &Arc<CudaBackend>,
            flat_base_ptr: u64,
            header: &FlatImageHeader,
            pos_embed_u16: Vec<u16>,
            cubin_path: &Path,
        ) -> anyhow::Result<Self> {
            Self::from_flat_weights_with_shared(
                backend,
                flat_base_ptr,
                header,
                pos_embed_u16,
                None,
                Some(cubin_path),
                None,
            )
        }

        pub fn from_flat_weights_with_shared(
            backend: &Arc<CudaBackend>,
            flat_base_ptr: u64,
            header: &FlatImageHeader,
            pos_embed_u16: Vec<u16>,
            shared_module: Option<Arc<PtxModule>>,
            cubin_path: Option<&Path>,
            shared_cublas_handle: Option<*mut c_void>,
        ) -> anyhow::Result<Self> {
            backend.make_current()?;
            let expected_pos = VIT_NUM_POS_EMBED * VIT_HIDDEN_SIZE;
            if pos_embed_u16.len() != expected_pos {
                bail!(
                    "pos_embed_u16 length {} != expected {expected_pos}",
                    pos_embed_u16.len()
                );
            }

            let by_name: HashMap<&str, (u64, u64)> = header
                .tensors
                .iter()
                .map(|t| (t.name.as_str(), (t.offset, t.len)))
                .collect();

            let view = |suffix: &str, expected_elems: usize| -> anyhow::Result<VitWeightBuf> {
                let full = format!("model.visual.{suffix}");
                let alt = format!("visual.{suffix}");
                let &(offset, len) = by_name
                    .get(full.as_str())
                    .or_else(|| by_name.get(alt.as_str()))
                    .ok_or_else(|| {
                        anyhow::anyhow!("missing bundled visual tensor `{full}` in .q4bin")
                    })?;
                let expected_bytes = (expected_elems * 2) as u64;
                if len != expected_bytes {
                    bail!(
                        "bundled visual tensor `{full}` has {len} bytes, expected {expected_bytes}"
                    );
                }
                Ok(VitWeightBuf::View(flat_base_ptr + offset))
            };

            let pos_embed_bf16 = match view("pos_embed.weight", expected_pos) {
                Ok(buf) => buf,
                Err(_) => {
                    let mut bytes = Vec::with_capacity(expected_pos * 2);
                    for &u in &pos_embed_u16 {
                        bytes.extend_from_slice(&u.to_le_bytes());
                    }
                    let mut dev = backend.alloc_device_bytes_raw(bytes.len())?;
                    dev.copy_from_host(&bytes)?;
                    VitWeightBuf::Owned(dev)
                }
            };
            let patch_embed_w = view("patch_embed.proj.weight", VIT_HIDDEN_SIZE * VIT_PATCH_DIM)?;
            let patch_embed_b = view("patch_embed.proj.bias", VIT_HIDDEN_SIZE)?;

            let mut blocks = Vec::with_capacity(VIT_DEPTH);
            for i in 0..VIT_DEPTH {
                let prefix = format!("blocks.{i}");
                blocks.push(VitBlockWeights {
                    norm1_w: view(&format!("{prefix}.norm1.weight"), VIT_HIDDEN_SIZE)?,
                    norm1_b: view(&format!("{prefix}.norm1.bias"), VIT_HIDDEN_SIZE)?,
                    norm2_w: view(&format!("{prefix}.norm2.weight"), VIT_HIDDEN_SIZE)?,
                    norm2_b: view(&format!("{prefix}.norm2.bias"), VIT_HIDDEN_SIZE)?,
                    qkv_w: view(
                        &format!("{prefix}.attn.qkv.weight"),
                        VIT_QKV_DIM * VIT_HIDDEN_SIZE,
                    )?,
                    qkv_b: view(&format!("{prefix}.attn.qkv.bias"), VIT_QKV_DIM)?,
                    proj_w: view(
                        &format!("{prefix}.attn.proj.weight"),
                        VIT_HIDDEN_SIZE * VIT_HIDDEN_SIZE,
                    )?,
                    proj_b: view(&format!("{prefix}.attn.proj.bias"), VIT_HIDDEN_SIZE)?,
                    fc1_w: view(
                        &format!("{prefix}.mlp.linear_fc1.weight"),
                        VIT_INTERMEDIATE_SIZE * VIT_HIDDEN_SIZE,
                    )?,
                    fc1_b: view(
                        &format!("{prefix}.mlp.linear_fc1.bias"),
                        VIT_INTERMEDIATE_SIZE,
                    )?,
                    fc2_w: view(
                        &format!("{prefix}.mlp.linear_fc2.weight"),
                        VIT_HIDDEN_SIZE * VIT_INTERMEDIATE_SIZE,
                    )?,
                    fc2_b: view(&format!("{prefix}.mlp.linear_fc2.bias"), VIT_HIDDEN_SIZE)?,
                });
            }

            let merger = VitMergerWeights {
                norm_w: view("merger.norm.weight", VIT_HIDDEN_SIZE)?,
                norm_b: view("merger.norm.bias", VIT_HIDDEN_SIZE)?,
                fc1_w: view(
                    "merger.linear_fc1.weight",
                    VIT_MERGER_HIDDEN_SIZE * VIT_MERGER_HIDDEN_SIZE,
                )?,
                fc1_b: view("merger.linear_fc1.bias", VIT_MERGER_HIDDEN_SIZE)?,
                fc2_w: view(
                    "merger.linear_fc2.weight",
                    VIT_OUT_HIDDEN_SIZE * VIT_MERGER_HIDDEN_SIZE,
                )?,
                fc2_b: view("merger.linear_fc2.bias", VIT_OUT_HIDDEN_SIZE)?,
            };

            let kernels = match (shared_module, cubin_path) {
                (Some(module), _) => VitKernels::from_module(module)?,
                (None, Some(path)) => VitKernels::load(backend, path)?,
                (None, None) => bail!(
                    "VisionEncoderGpu::from_flat_weights_with_shared requires either shared_module or cubin_path"
                ),
            };
            let cublas = match shared_cublas_handle {
                Some(handle) => CublasVisionGemm::from_shared_handle(handle, backend.raw_stream())?,
                None => CublasVisionGemm::new(backend.raw_stream())?,
            };
            let fp8 = Self::try_build_fp8_pack(backend, &kernels, &blocks, &merger);

            Ok(Self {
                pos_embed_bf16,
                patch_embed_w,
                patch_embed_b,
                blocks,
                merger,
                fp8,
                kernels,
                nvjpeg: NvJpegHardwareDecoder::try_load(),
                cublas,
                scratch: Mutex::new(VitScratchBuffers::default()),
            })
        }

        pub fn preprocess_and_patchify_on_gpu(
            &self,
            backend: &CudaBackend,
            raw_bytes: &[u8],
            max_pixels: u64,
            d_patches_out: &mut DeviceBuffer,
            stream: &CudaStream,
        ) -> anyhow::Result<Option<PatchGeometry>> {
            let (Some(nvjpeg), Some(patch_fn)) = (
                self.nvjpeg.as_ref(),
                self.kernels.vit_resize_norm_patchify_rgb_v35_sm120.as_ref(),
            ) else {
                return Ok(None);
            };
            let Some((dev_rgb, src_h, src_w)) =
                nvjpeg.decode_jpeg_to_vram(backend, raw_bytes, stream.raw())?
            else {
                return Ok(None);
            };
            let effective_max = if max_pixels == 0 {
                super::VIT_DEFAULT_MAX_PIXELS
            } else {
                max_pixels
            };
            let effective_min = super::VIT_DEFAULT_MIN_PIXELS.min(effective_max);
            let (dst_h, dst_w) = super::smart_resize(
                src_h,
                src_w,
                super::VIT_SMART_RESIZE_FACTOR,
                effective_min,
                effective_max,
            );
            let grid_h = (dst_h as usize) / super::VIT_PATCH_SIZE;
            let grid_w = (dst_w as usize) / super::VIT_PATCH_SIZE;
            let required = super::device_patch_bytes(grid_h, grid_w)
                .context("invalid GPU patch dimensions")?;
            if required > d_patches_out.bytes() {
                bail!("image needs {required} patch bytes but got {}", d_patches_out.bytes());
            }
            let num_patches = grid_h * grid_w;
            let num_merged = (grid_h / VIT_SPATIAL_MERGE_SIZE) * (grid_w / VIT_SPATIAL_MERGE_SIZE);
            let mut p_src = dev_rgb.device_ptr();
            let mut sh = src_h as i32;
            let mut sw = src_w as i32;
            let mut dh = dst_h as i32;
            let mut dw = dst_w as i32;
            let mut p_out = d_patches_out.device_ptr();
            unsafe {
                let mut args: [*mut c_void; 6] = [
                    (&mut p_src as *mut u64).cast(),
                    (&mut p_out as *mut u64).cast(),
                    (&mut sh as *mut i32).cast(),
                    (&mut sw as *mut i32).cast(),
                    (&mut dh as *mut i32).cast(),
                    (&mut dw as *mut i32).cast(),
                ];
                patch_fn.launch((num_patches as u32, 1, 1), (256, 1, 1), 0, stream.raw(), &mut args)?;
            }
            stream.synchronize()?;
            Ok(Some(((1, grid_h, grid_w), num_patches, num_merged)))
        }

        fn try_build_fp8_pack(
            backend: &CudaBackend,
            kernels: &VitKernels,
            blocks: &[VitBlockWeights],
            merger: &VitMergerWeights,
        ) -> Option<VitFp8Pack> {
            if std::env::var("QWEN4_VIT_FP8")
                .ok()
                .as_deref()
                .is_some_and(|v| matches!(v.trim(), "0" | "false" | "off"))
            {
                return None;
            }
            let props = backend.device_properties();
            if props.sm_major < 12 {
                return None;
            }
            let (Some(absmax_fn), Some(quant_fn)) = (
                kernels.vit_bf16_absmax_scale_f32.as_ref(),
                kernels.vit_bf16_to_fp8_e4m3_tensor.as_ref(),
            ) else {
                return None;
            };
            let lt = CublasLtFp8VisionGemm::try_new(backend)?;
            let stream = backend.raw_stream();
            let profile = props.hardware_profile();
            let first_block = super::first_vit_fp8_block(&profile);
            let blocks = blocks.get(first_block..)?;
            let slots = super::vit_fp8_slots(blocks.len())?;
            let arena = super::reserve_vit_fp8_arena(
                &profile,
                slots.last()?.end(),
                |bytes| backend.alloc_device_bytes_raw(bytes).ok(),
            );
            let mut uploads = Vec::with_capacity(slots.len());
            let mut slots = slots.into_iter();
            let mut prepare = |src_ptr| {
                let slot = slots.next()?;
                let (data, scale) = if let Some(buf) = &arena {
                    let base = buf.device_ptr();
                    (
                        VitWeightBuf::View(base + slot.data as u64),
                        VitWeightBuf::View(base + slot.scale as u64),
                    )
                } else {
                    (
                        VitWeightBuf::Owned(backend.alloc_device_bytes_raw(slot.elems).ok()?),
                        VitWeightBuf::Owned(backend.alloc_device_bytes(4).ok()?),
                    )
                };
                uploads.push(((src_ptr, data.device_ptr(), scale.device_ptr()), slot.elems));
                Some(VitFp8Weight { data, scale })
            };
            let mut fp8_blocks = Vec::with_capacity(blocks.len());
            for blk in blocks {
                fp8_blocks.push(VitFp8BlockWeights {
                    qkv_w: prepare(blk.qkv_w.device_ptr())?,
                    proj_w: prepare(blk.proj_w.device_ptr())?,
                    fc1_w: prepare(blk.fc1_w.device_ptr())?,
                    fc2_w: prepare(blk.fc2_w.device_ptr())?,
                });
            }
            let merger_fc1_w = prepare(merger.fc1_w.device_ptr())?;
            let merger_fc2_w = prepare(merger.fc2_w.device_ptr())?;
            if let Err(error) = super::run_vit_fp8_uploads(
                &uploads,
                |&(ptrs, elems)| {
                    Self::launch_bf16_to_fp8_raw(backend, (absmax_fn, quant_fn), stream, ptrs, elems)
                },
                || backend.synchronize_raw_stream(stream).map_err(Into::into),
            ) {
                tracing::warn!(%error, "vision FP8 conversion failed");
                return None;
            }
            tracing::info!(
                blocks = fp8_blocks.len(),
                arena = arena.is_some(),
                first_block,
                "prepared FP8 vision weights"
            );
            Some(VitFp8Pack {
                lt,
                first_block,
                blocks: fp8_blocks,
                merger_fc1_w,
                merger_fc2_w,
                _arena: arena,
            })
        }

        fn launch_bf16_to_fp8_raw(
            backend: &CudaBackend,
            fns: (&CudaFunction, &CudaFunction),
            stream: *mut c_void,
            ptrs: (u64, u64, u64),
            elems: usize,
        ) -> anyhow::Result<()> {
            let (absmax_fn, quant_fn) = fns;
            let (src_bf16, dst_fp8, d_scale) = ptrs;
            unsafe {
                backend.memset_zero_raw_async(d_scale, 4, stream)?;
            }
            let mut p_src = src_bf16;
            let mut p_dst = dst_fp8;
            let mut p_scale = d_scale;
            let mut total = elems as i32;
            let grid = ((elems as u32).div_ceil(256)).clamp(1, 256);
            unsafe {
                let mut args1: [*mut c_void; 3] = [
                    ptr::from_mut(&mut p_src).cast(),
                    ptr::from_mut(&mut p_scale).cast(),
                    ptr::from_mut(&mut total).cast(),
                ];
                absmax_fn.launch((grid, 1, 1), (256, 1, 1), 0, stream, &mut args1)?;
                let mut args2: [*mut c_void; 4] = [
                    ptr::from_mut(&mut p_src).cast(),
                    ptr::from_mut(&mut p_dst).cast(),
                    ptr::from_mut(&mut p_scale).cast(),
                    ptr::from_mut(&mut total).cast(),
                ];
                quant_fn.launch((grid, 1, 1), (256, 1, 1), 0, stream, &mut args2)?;
            }
            Ok(())
        }

        pub fn using_fp8_weights(&self) -> bool {
            self.fp8.is_some()
        }

        pub fn using_v9_pure_bf16_kernels(&self) -> bool {
            self.kernels.v9.is_complete()
        }

        pub fn v9_fast_kernels(&self) -> &V9VitFastKernels {
            &self.kernels.v9
        }

        pub fn pos_embed_bf16_device_ptr(&self) -> u64 {
            self.pos_embed_bf16.device_ptr()
        }

        fn launch_vit_fp8_gemm(
            &self,
            fp8_fn: &CudaFunction,
            stream: *mut c_void,
            ptrs: (u64, u64, u64, u64),
            dims: (i32, i32, i32),
            out_is_bf16: i32,
        ) -> anyhow::Result<()> {
            let (mut wp, mut xp, mut y_bf, mut y_f) = ptrs;
            let (mut n_out, mut m, mut k) = dims;
            let mut is_bf = out_is_bf16;
            let grid = ((n_out as u32).div_ceil(32), (m as u32).div_ceil(32), 1);
            unsafe {
                let mut args: [*mut c_void; 8] = [
                    (&raw mut wp).cast(),
                    (&raw mut xp).cast(),
                    (&raw mut y_bf).cast(),
                    (&raw mut y_f).cast(),
                    (&raw mut n_out).cast(),
                    (&raw mut m).cast(),
                    (&raw mut k).cast(),
                    (&raw mut is_bf).cast(),
                ];
                fp8_fn.launch(grid, (128, 1, 1), 0, stream, &mut args)?;
            }
            Ok(())
        }

        pub fn gemm_bf16_bf16(
            &self,
            stream: *mut c_void,
            w_bf16: u64,
            x_bf16: u64,
            y_bf16: u64,
            dims: (i32, i32, i32),
        ) -> anyhow::Result<()> {
            if super::use_vit_dynamic_fp8(self.fp8.as_ref().map(|p| p.first_block))
                && let Some(fp8_fn) = self.kernels.v9.vit_gemm_fp8_tc_v34_sm120.as_ref()
            {
                return self.launch_vit_fp8_gemm(fp8_fn, stream, (w_bf16, x_bf16, y_bf16, 0), dims, 1);
            }
            self.cublas.bind_stream(stream)?;
            self.cublas.gemm_bf16_bf16(w_bf16, x_bf16, y_bf16, dims)
        }

        fn gemm_bf16_f32_fast(
            &self,
            stream: *mut c_void,
            w_bf16: u64,
            x_bf16: u64,
            y_f32: u64,
            dims: (i32, i32, i32),
        ) -> anyhow::Result<()> {
            if super::use_vit_dynamic_fp8(self.fp8.as_ref().map(|p| p.first_block))
                && let Some(fp8_fn) = self.kernels.v9.vit_gemm_fp8_tc_v34_sm120.as_ref()
            {
                return self.launch_vit_fp8_gemm(fp8_fn, stream, (w_bf16, x_bf16, 0, y_f32), dims, 0);
            }
            self.cublas.gemm_bf16_f32(w_bf16, x_bf16, y_f32, dims)
        }

        pub fn load(
            backend: &Arc<CudaBackend>,
            checkpoint_dir: &Path,
            cubin_path: &Path,
        ) -> anyhow::Result<Self> {
            backend.make_current()?;

            let index = index_visual_tensors(checkpoint_dir)?;
            let mut open_files: BTreeMap<PathBuf, File> = BTreeMap::new();

            let mut read_bf16_bytes =
                |suffix: &str, expected_elems: usize| -> anyhow::Result<Vec<u8>> {
                    let entry = lookup_visual_entry(&index, suffix)?;
                    if entry.dtype != "BF16" {
                        bail!(
                            "visual tensor `{suffix}` has dtype `{}`, expected `BF16`",
                            entry.dtype
                        );
                    }
                    let expected_bytes = expected_elems * 2;
                    if entry.byte_len != expected_bytes {
                        bail!(
                            "visual tensor `{suffix}` has {0} bytes, expected {expected_bytes}",
                            entry.byte_len
                        );
                    }
                    let file = match open_files.get_mut(&entry.shard_path) {
                        Some(f) => f,
                        None => {
                            let f = File::open(&entry.shard_path).with_context(|| {
                                format!("failed to open shard {}", entry.shard_path.display())
                            })?;
                            open_files.insert(entry.shard_path.clone(), f);
                            open_files
                                .get_mut(&entry.shard_path)
                                .expect("just inserted shard file")
                        }
                    };
                    file.seek(SeekFrom::Start(entry.file_offset))
                        .with_context(|| format!("failed to seek to `{suffix}`"))?;
                    let mut buf = vec![0u8; expected_bytes];
                    file.read_exact(&mut buf)
                        .with_context(|| format!("failed to read `{suffix}`"))?;
                    Ok(buf)
                };

            let pos_bytes =
                read_bf16_bytes("pos_embed.weight", VIT_NUM_POS_EMBED * VIT_HIDDEN_SIZE)?;
            let mut pos_embed_dev = backend.alloc_device_bytes_raw(pos_bytes.len())?;
            pos_embed_dev.copy_from_host(&pos_bytes)?;
            let pos_embed_bf16 = VitWeightBuf::Owned(pos_embed_dev);

            let mut upload = |suffix: &str, elems: usize| -> anyhow::Result<VitWeightBuf> {
                let bytes = read_bf16_bytes(suffix, elems)?;
                let mut dev = backend.alloc_device_bytes_raw(bytes.len())?;
                dev.copy_from_host(&bytes)?;
                Ok(VitWeightBuf::Owned(dev))
            };

            let patch_embed_w = upload("patch_embed.proj.weight", VIT_HIDDEN_SIZE * VIT_PATCH_DIM)?;
            let patch_embed_b = upload("patch_embed.proj.bias", VIT_HIDDEN_SIZE)?;

            let mut blocks = Vec::with_capacity(VIT_DEPTH);
            for i in 0..VIT_DEPTH {
                let prefix = format!("blocks.{i}");
                blocks.push(VitBlockWeights {
                    norm1_w: upload(&format!("{prefix}.norm1.weight"), VIT_HIDDEN_SIZE)?,
                    norm1_b: upload(&format!("{prefix}.norm1.bias"), VIT_HIDDEN_SIZE)?,
                    norm2_w: upload(&format!("{prefix}.norm2.weight"), VIT_HIDDEN_SIZE)?,
                    norm2_b: upload(&format!("{prefix}.norm2.bias"), VIT_HIDDEN_SIZE)?,
                    qkv_w: upload(
                        &format!("{prefix}.attn.qkv.weight"),
                        VIT_QKV_DIM * VIT_HIDDEN_SIZE,
                    )?,
                    qkv_b: upload(&format!("{prefix}.attn.qkv.bias"), VIT_QKV_DIM)?,
                    proj_w: upload(
                        &format!("{prefix}.attn.proj.weight"),
                        VIT_HIDDEN_SIZE * VIT_HIDDEN_SIZE,
                    )?,
                    proj_b: upload(&format!("{prefix}.attn.proj.bias"), VIT_HIDDEN_SIZE)?,
                    fc1_w: upload(
                        &format!("{prefix}.mlp.linear_fc1.weight"),
                        VIT_INTERMEDIATE_SIZE * VIT_HIDDEN_SIZE,
                    )?,
                    fc1_b: upload(
                        &format!("{prefix}.mlp.linear_fc1.bias"),
                        VIT_INTERMEDIATE_SIZE,
                    )?,
                    fc2_w: upload(
                        &format!("{prefix}.mlp.linear_fc2.weight"),
                        VIT_HIDDEN_SIZE * VIT_INTERMEDIATE_SIZE,
                    )?,
                    fc2_b: upload(&format!("{prefix}.mlp.linear_fc2.bias"), VIT_HIDDEN_SIZE)?,
                });
            }

            let merger = VitMergerWeights {
                norm_w: upload("merger.norm.weight", VIT_HIDDEN_SIZE)?,
                norm_b: upload("merger.norm.bias", VIT_HIDDEN_SIZE)?,
                fc1_w: upload(
                    "merger.linear_fc1.weight",
                    VIT_MERGER_HIDDEN_SIZE * VIT_MERGER_HIDDEN_SIZE,
                )?,
                fc1_b: upload("merger.linear_fc1.bias", VIT_MERGER_HIDDEN_SIZE)?,
                fc2_w: upload(
                    "merger.linear_fc2.weight",
                    VIT_OUT_HIDDEN_SIZE * VIT_MERGER_HIDDEN_SIZE,
                )?,
                fc2_b: upload("merger.linear_fc2.bias", VIT_OUT_HIDDEN_SIZE)?,
            };

            let kernels = VitKernels::load(backend, cubin_path)?;
            let cublas = CublasVisionGemm::new(backend.raw_stream())?;
            let fp8 = Self::try_build_fp8_pack(backend, &kernels, &blocks, &merger);

            Ok(Self {
                pos_embed_bf16,
                patch_embed_w,
                patch_embed_b,
                blocks,
                merger,
                fp8,
                kernels,
                nvjpeg: NvJpegHardwareDecoder::try_load(),
                cublas,
                scratch: Mutex::new(VitScratchBuffers::default()),
            })
        }

        pub fn prewarm_scratch_arena(
            &self,
            backend: &CudaBackend,
            max_patches: usize,
        ) -> anyhow::Result<()> {
            self.prewarm_scratch_arena_with_input(backend, max_patches, None)
        }

        pub(crate) fn prewarm_scratch_arena_with_input(
            &self,
            backend: &CudaBackend,
            max_patches: usize,
            reserved: Option<PinnedHostBuffer>,
        ) -> anyhow::Result<()> {
            if max_patches == 0 {
                return Ok(());
            }
            backend.make_current()?;
            let mut scratch = self
                .scratch
                .lock()
                .map_err(|_| anyhow::anyhow!("VisionEncoderGpu scratch mutex poisoned"))?;
            let max_merged = max_patches.div_ceil(4).max(1);
            let act_elem_bytes = if self.using_v9_pure_bf16_kernels() { 2 } else { 4 };
            let full_grid = backend.device_properties().sm_count == qwen4_core::RTX_PRO_6000_SM_COUNT
                && self.using_v9_pure_bf16_kernels();
            let packed_bytes = super::vit_prewarm_bytes(max_patches, full_grid)
                .context("vision scratch exceeds the maximum patch grid")?;
            let _ = ensure_device_buf(&mut scratch.d_packed_in, backend, packed_bytes)?;
            super::take_vit_reservation(
                &mut scratch.h_pinned_in, reserved, packed_bytes, PinnedHostBuffer::len,
            );
            let _ = ensure_pinned_buf(&mut scratch.h_pinned_in, backend, packed_bytes)?;
            let _ = ensure_device_buf(
                &mut scratch.d_norm,
                backend,
                max_patches * VIT_HIDDEN_SIZE * act_elem_bytes,
            )?;
            let bf16_elems = (max_patches * VIT_INTERMEDIATE_SIZE)
                .max(max_patches * VIT_PATCH_DIM)
                .max(max_patches * VIT_QKV_DIM)
                .max(max_merged * VIT_MERGER_HIDDEN_SIZE);
            let _ = ensure_device_buf(&mut scratch.d_bf16, backend, bf16_elems * 2)?;
            let _ = ensure_device_buf(
                &mut scratch.d_x,
                backend,
                max_patches * VIT_HIDDEN_SIZE * act_elem_bytes,
            )?;
            let qkv_or_mlp_elems = (max_patches * VIT_INTERMEDIATE_SIZE)
                .max(max_patches * VIT_QKV_DIM)
                .max(max_merged * VIT_MERGER_HIDDEN_SIZE);
            let _ = ensure_device_buf(&mut scratch.d_qkv_or_mlp, backend, qkv_or_mlp_elems * 4)?;
            let _ = ensure_device_buf(
                &mut scratch.d_attn_or_proj,
                backend,
                max_patches * VIT_HIDDEN_SIZE * act_elem_bytes,
            )?;
            let _ = ensure_device_buf(&mut scratch.d_img_patch_offsets, backend, 4096)?;
            Ok(())
        }

        pub fn encode_image_refs_into_device_ptr(
            &self,
            backend: &CudaBackend,
            images: &[&PreprocessedImage],
            dst_dev_ptr: u64,
            dst_cap_bytes: usize,
        ) -> anyhow::Result<usize> {
            backend.make_current()?;
            if images.is_empty() {
                return Ok(0);
            }
            let total_merged: usize = images.iter().map(|img| img.num_merged_tokens).sum();
            let needed_bytes = total_merged * VIT_OUT_HIDDEN_SIZE * 4;
            if needed_bytes > dst_cap_bytes {
                anyhow::bail!(
                    "ViT output buffer too small: needed {needed_bytes} bytes, got {dst_cap_bytes}"
                );
            }
            let mut scratch = self
                .scratch
                .lock()
                .map_err(|_| anyhow::anyhow!("VisionEncoderGpu scratch mutex poisoned"))?;
            self.encode_image_refs_into_out(backend, images, &mut scratch, dst_dev_ptr)
        }

        pub fn encode_image_refs_to_device(
            &self,
            backend: &CudaBackend,
            images: &[&PreprocessedImage],
        ) -> anyhow::Result<(DeviceBuffer, usize)> {
            backend.make_current()?;
            if images.is_empty() {
                return Ok((backend.alloc_device_bytes_raw(0)?, 0));
            }
            let total_merged: usize = images.iter().map(|img| img.num_merged_tokens).sum();
            let d_out = backend.alloc_device_bytes_raw(total_merged * VIT_OUT_HIDDEN_SIZE * 4)?;
            let mut scratch = self
                .scratch
                .lock()
                .map_err(|_| anyhow::anyhow!("VisionEncoderGpu scratch mutex poisoned"))?;
            let encoded_merged =
                self.encode_image_refs_into_out(backend, images, &mut scratch, d_out.device_ptr())?;
            Ok((d_out, encoded_merged))
        }

        pub fn encode_images_to_device(
            &self,
            backend: &CudaBackend,
            images: &[PreprocessedImage],
        ) -> anyhow::Result<(DeviceBuffer, usize)> {
            let refs: Vec<&PreprocessedImage> = images.iter().collect();
            self.encode_image_refs_to_device(backend, &refs)
        }

        pub fn encode_image_refs(
            &self,
            backend: &CudaBackend,
            images: &[&PreprocessedImage],
        ) -> anyhow::Result<Vec<f32>> {
            backend.make_current()?;
            if images.is_empty() {
                return Ok(Vec::new());
            }
            let total_merged: usize = images.iter().map(|img| img.num_merged_tokens).sum();
            if total_merged == 0 {
                return Ok(Vec::new());
            }
            let out_bytes = total_merged * VIT_OUT_HIDDEN_SIZE * 4;
            let mut scratch = self
                .scratch
                .lock()
                .map_err(|_| anyhow::anyhow!("VisionEncoderGpu scratch mutex poisoned"))?;
            let out_ptr = ensure_device_buf(&mut scratch.d_out, backend, out_bytes)?.device_ptr();
            let encoded_merged =
                self.encode_image_refs_into_out(backend, images, &mut scratch, out_ptr)?;
            backend.synchronize()?;
            let total_floats = encoded_merged * VIT_OUT_HIDDEN_SIZE;
            let mut host = vec![0.0_f32; total_floats];
            let d_out = scratch
                .d_out
                .as_ref()
                .expect("d_out allocated before encode_image_refs_into_out");
            download_f32(d_out, &mut host)?;
            Ok(host)
        }

        pub fn encode_images(
            &self,
            backend: &CudaBackend,
            images: &[PreprocessedImage],
        ) -> anyhow::Result<Vec<f32>> {
            let refs: Vec<&PreprocessedImage> = images.iter().collect();
            self.encode_image_refs(backend, &refs)
        }

        fn encode_image_refs_into_out(
            &self,
            backend: &CudaBackend,
            images: &[&PreprocessedImage],
            scratch: &mut VitScratchBuffers,
            d_out_ptr: u64,
        ) -> anyhow::Result<usize> {
            let mut total_patches = 0usize;
            let mut total_merged = 0usize;
            let mut cu_seqlens: Vec<i32> = Vec::with_capacity(images.len() + 1);
            cu_seqlens.push(0);

            for (idx, img) in images.iter().enumerate() {
                let (t, h, w) = img.grid_thw;
                let expected_patches = t * h * w;
                if t == 0
                    || h == 0
                    || w == 0
                    || !h.is_multiple_of(VIT_SPATIAL_MERGE_SIZE)
                    || !w.is_multiple_of(VIT_SPATIAL_MERGE_SIZE)
                {
                    bail!("image {idx} has invalid grid_thw {:?}", img.grid_thw);
                }
                if img.num_patches != expected_patches {
                    bail!(
                        "image {idx} num_patches {} != t*h*w {}",
                        img.num_patches,
                        expected_patches
                    );
                }
                let expected_merged =
                    t * (h / VIT_SPATIAL_MERGE_SIZE) * (w / VIT_SPATIAL_MERGE_SIZE);
                if img.num_merged_tokens != expected_merged {
                    bail!(
                        "image {idx} num_merged_tokens {} != expected {}",
                        img.num_merged_tokens,
                        expected_merged
                    );
                }
                if img.patches_f32.len() != expected_patches * VIT_PATCH_DIM {
                    bail!(
                        "image {idx} patches_f32 len {} != {}",
                        img.patches_f32.len(),
                        expected_patches * VIT_PATCH_DIM
                    );
                }
                if img.rope_cos.len() != expected_patches * VIT_ROPE_HALF_DIM
                    || img.rope_sin.len() != expected_patches * VIT_ROPE_HALF_DIM
                {
                    bail!(
                        "image {idx} 2D RoPE table len mismatch (cos={}, sin={}, expected={})",
                        img.rope_cos.len(),
                        img.rope_sin.len(),
                        expected_patches * VIT_ROPE_HALF_DIM
                    );
                }
                total_patches += expected_patches;
                total_merged += expected_merged;
                let frame_patches = (h * w) as i32;
                let mut running = *cu_seqlens.last().expect("non-empty cu_seqlens");
                for _ in 0..t {
                    running += frame_patches;
                    cu_seqlens.push(running);
                }
            }

            if total_patches > CUDA_MAX_GRID_Y {
                bail!(
                    "batch has {total_patches} visual patches, exceeding CUDA gridDim.y limit ({CUDA_MAX_GRID_Y})"
                );
            }

            let mut grids = Vec::with_capacity(images.len());
            for img in images {
                grids.push(img.grid_thw);
            }
            let use_v9_bf16 = self.using_v9_pure_bf16_kernels();
            if !use_v9_bf16 {
                bail!("VisionEncoderGpu requires V9 pure-BF16 ViT kernels in cubin");
            }
            let all_pos_embed: Option<Vec<f32>> = None;

            let stream = backend.raw_stream();
            self.cublas.bind_stream(stream)?;

            if scratch.h2d_stream.is_none() {
                scratch.h2d_stream = Some(backend.create_stream()?);
            }
            if scratch.h2d_done_event.is_none() {
                scratch.h2d_done_event = Some(backend.create_event()?);
            }
            if scratch.compute_done_event.is_none() {
                scratch.compute_done_event = Some(backend.create_event()?);
            }

            let layout = VitPackedInputLayout::compute(
                total_patches,
                cu_seqlens.len(),
                images.len(),
                !use_v9_bf16,
            );
            let mut used_uma_slot: Option<usize> = None;
            let d_packed_in_ptr = if backend.supports_host_numa_vmm() {
                let slot = scratch.uma_slot_idx & 1;
                scratch.uma_slot_idx = (slot + 1) & 1;
                if scratch.uma_slot_events[slot].is_none() {
                    scratch.uma_slot_events[slot] = Some(backend.create_event()?);
                }
                if scratch.uma_slot_in_flight[slot] {
                    if let Some(ev) = scratch.uma_slot_events[slot].as_ref() {
                        ev.synchronize()?;
                    }
                    scratch.uma_slot_in_flight[slot] = false;
                }
                let need_alloc = scratch.uma_packed_in[slot]
                    .as_ref()
                    .is_none_or(|b| b.len() < layout.total_bytes);
                if need_alloc {
                    scratch.uma_packed_in[slot] = backend.alloc_host_numa_vmm(layout.total_bytes).ok();
                }
                if let Some(vmm) = scratch.uma_packed_in[slot].as_mut() {
                    pack_vit_inputs_into(
                        &layout,
                        images,
                        &cu_seqlens,
                        all_pos_embed.as_deref(),
                        &mut vmm.as_mut_slice()[..layout.total_bytes],
                    );
                    std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                    used_uma_slot = Some(slot);
                    vmm.device_ptr()
                } else {
                    0
                }
            } else {
                0
            };

            let d_packed_in_ptr = if used_uma_slot.is_some() {
                d_packed_in_ptr
            } else {
                if scratch.h2d_in_flight {
                    scratch
                        .h2d_stream
                        .as_ref()
                        .expect("h2d_stream initialized")
                        .synchronize()?;
                    let needs_dev_realloc = scratch
                        .d_packed_in
                        .as_ref()
                        .is_none_or(|b| b.bytes() < layout.total_bytes);
                    if needs_dev_realloc {
                        backend.synchronize()?;
                    }
                }

                let pinned_in =
                    ensure_pinned_buf(&mut scratch.h_pinned_in, backend, layout.total_bytes)?;
                pack_vit_inputs_into(
                    &layout,
                    images,
                    &cu_seqlens,
                    all_pos_embed.as_deref(),
                    pinned_in.as_mut_slice(),
                );
                let dev_ptr =
                    ensure_device_buf(&mut scratch.d_packed_in, backend, layout.total_bytes)?
                        .device_ptr();

                {
                    let h2d_stream = scratch.h2d_stream.as_ref().expect("h2d_stream initialized");
                    let h2d_done = scratch
                        .h2d_done_event
                        .as_ref()
                        .expect("h2d_done_event initialized");
                    let compute_done = scratch
                        .compute_done_event
                        .as_ref()
                        .expect("compute_done_event initialized");
                    let pinned_slice = &scratch
                        .h_pinned_in
                        .as_ref()
                        .expect("h_pinned_in initialized")
                        .as_slice()[..layout.total_bytes];

                    if scratch.h2d_in_flight {
                        h2d_stream.wait_event(compute_done)?;
                    }
                    unsafe {
                        backend.copy_htod_async_on_stream(
                            dev_ptr,
                            pinned_slice,
                            h2d_stream.raw(),
                        )?;
                    }
                    h2d_done.record_on(h2d_stream)?;
                    unsafe {
                        h2d_done.wait_on_raw_stream(stream)?;
                    }
                }
                dev_ptr
            };

            let d_patches_ptr = d_packed_in_ptr + layout.patches_offset as u64;
            let d_cos_ptr = d_packed_in_ptr + layout.cos_offset as u64;
            let d_sin_ptr = d_packed_in_ptr + layout.sin_offset as u64;
            let d_cu_seqlens_ptr = d_packed_in_ptr + layout.cu_seqlens_offset as u64;
            let d_grid_thw_ptr = d_packed_in_ptr + layout.grid_thw_offset as u64;

            let act_elem_bytes = 2;
            let d_norm_ptr = ensure_device_buf(
                &mut scratch.d_norm,
                backend,
                total_patches * VIT_HIDDEN_SIZE * act_elem_bytes,
            )?
            .device_ptr();
            let bf16_elems = (total_patches * VIT_INTERMEDIATE_SIZE)
                .max(total_patches * VIT_PATCH_DIM)
                .max(total_patches * VIT_QKV_DIM)
                .max(total_merged * VIT_MERGER_HIDDEN_SIZE);
            let d_bf16_ptr =
                ensure_device_buf(&mut scratch.d_bf16, backend, bf16_elems * 2)?.device_ptr();
            let d_x_ptr = ensure_device_buf(
                &mut scratch.d_x,
                backend,
                total_patches * VIT_HIDDEN_SIZE * act_elem_bytes,
            )?
            .device_ptr();
            let qkv_or_mlp_elems = (total_patches * VIT_INTERMEDIATE_SIZE)
                .max(total_patches * VIT_QKV_DIM)
                .max(total_merged * VIT_MERGER_HIDDEN_SIZE);
            let d_qkv_or_mlp_ptr =
                ensure_device_buf(&mut scratch.d_qkv_or_mlp, backend, qkv_or_mlp_elems * 4)?
                    .device_ptr();
            let d_attn_or_proj_ptr = ensure_device_buf(
                &mut scratch.d_attn_or_proj,
                backend,
                total_patches * VIT_HIDDEN_SIZE * act_elem_bytes,
            )?
            .device_ptr();
            let (d_act_fp8_ptr, d_act_scale_ptr) = if self.fp8.is_some() {
                let fp8_ptr =
                    ensure_device_buf(&mut scratch.d_act_fp8, backend, bf16_elems)?.device_ptr();
                let sc_ptr = ensure_device_buf(&mut scratch.d_act_scale, backend, 4)?.device_ptr();
                (fp8_ptr, sc_ptr)
            } else {
                (0, 0)
            };

            let n_i32 = total_patches as i32;
            let num_segs_i32 = (cu_seqlens.len() - 1) as i32;
            let m_merged_i32 = total_merged as i32;

            let fp8_gemm_bf16 = |w: &VitFp8Weight,
                                 x_bf16: u64,
                                 y_bf16: u64,
                                 dims: (i32, i32, i32)|
             -> anyhow::Result<bool> {
                const CUDA_R_16BF: c_int = 14;
                if !super::vit_fp8_gemm_shape_supported(dims.0, dims.1, dims.2) {
                    return Ok(false);
                }
                let (Some(pack), Some(absmax_fn), Some(quant_fn)) = (
                    self.fp8.as_ref(),
                    self.kernels.vit_bf16_absmax_scale_f32.as_ref(),
                    self.kernels.vit_bf16_to_fp8_e4m3_tensor.as_ref(),
                ) else {
                    return Ok(false);
                };
                Self::launch_bf16_to_fp8_raw(
                    backend,
                    (absmax_fn, quant_fn),
                    stream,
                    (x_bf16, d_act_fp8_ptr, d_act_scale_ptr),
                    (dims.1 as usize) * (dims.2 as usize),
                )?;
                pack.lt.gemm_fp8(
                    stream,
                    (w.data.device_ptr(), w.scale.device_ptr()),
                    (d_act_fp8_ptr, d_act_scale_ptr),
                    y_bf16,
                    CUDA_R_16BF,
                    dims,
                )?;
                Ok(true)
            };
            let fp8_gemm_f32 = |w: &VitFp8Weight,
                                x_bf16: u64,
                                y_f32: u64,
                                dims: (i32, i32, i32)|
             -> anyhow::Result<bool> {
                const CUDA_R_32F: c_int = 0;
                if !super::vit_fp8_gemm_shape_supported(dims.0, dims.1, dims.2) {
                    return Ok(false);
                }
                let (Some(pack), Some(absmax_fn), Some(quant_fn)) = (
                    self.fp8.as_ref(),
                    self.kernels.vit_bf16_absmax_scale_f32.as_ref(),
                    self.kernels.vit_bf16_to_fp8_e4m3_tensor.as_ref(),
                ) else {
                    return Ok(false);
                };
                Self::launch_bf16_to_fp8_raw(
                    backend,
                    (absmax_fn, quant_fn),
                    stream,
                    (x_bf16, d_act_fp8_ptr, d_act_scale_ptr),
                    (dims.1 as usize) * (dims.2 as usize),
                )?;
                pack.lt.gemm_fp8(
                    stream,
                    (w.data.device_ptr(), w.scale.device_ptr()),
                    (d_act_fp8_ptr, d_act_scale_ptr),
                    y_f32,
                    CUDA_R_32F,
                    dims,
                )?;
                Ok(true)
            };

            if use_v9_bf16 {
                let d_img_offsets_ptr = if cu_seqlens.len() == images.len() + 1 {
                    d_cu_seqlens_ptr
                } else {
                    let img_offsets = compute_img_patch_offsets(&grids);
                    let byte_len = std::mem::size_of_val(img_offsets.as_slice());
                    let dev =
                        ensure_device_buf(&mut scratch.d_img_patch_offsets, backend, byte_len)?;
                    let raw_bytes = unsafe {
                        std::slice::from_raw_parts(img_offsets.as_ptr().cast::<u8>(), byte_len)
                    };
                    dev.copy_from_host(raw_bytes)?;
                    dev.device_ptr()
                };

                self.launch_f32_to_bf16(
                    stream,
                    d_patches_ptr,
                    d_bf16_ptr,
                    total_patches * VIT_PATCH_DIM,
                )?;
                self.gemm_bf16_bf16(
                    stream,
                    self.patch_embed_w.device_ptr(),
                    d_bf16_ptr,
                    d_x_ptr,
                    (VIT_HIDDEN_SIZE as i32, n_i32, VIT_PATCH_DIM as i32),
                )?;
                self.launch_v9_pos_embed_interp_bf16(
                    stream,
                    d_grid_thw_ptr,
                    d_img_offsets_ptr,
                    d_x_ptr,
                    (images.len() as i32, n_i32),
                )?;

                for (blk_idx, blk) in self.blocks.iter().enumerate() {
                    if blk_idx == 0 {
                        self.launch_v9_residual_add_ln_bf16(
                            stream,
                            (d_x_ptr, 0, 0, 0),
                            (blk.norm1_w.device_ptr(), blk.norm1_b.device_ptr()),
                            d_norm_ptr,
                            (n_i32, VIT_HIDDEN_SIZE as i32),
                        )?;
                    } else {
                        let prev_blk = &self.blocks[blk_idx - 1];
                        self.launch_v9_residual_add_ln_bf16(
                            stream,
                            (
                                d_attn_or_proj_ptr,
                                prev_blk.fc2_b.device_ptr(),
                                d_x_ptr,
                                d_x_ptr,
                            ),
                            (blk.norm1_w.device_ptr(), blk.norm1_b.device_ptr()),
                            d_norm_ptr,
                            (n_i32, VIT_HIDDEN_SIZE as i32),
                        )?;
                    }

                    let packed = self.fp8.as_ref().and_then(|p| {
                        p.blocks.get(blk_idx.checked_sub(p.first_block)?)
                    });
                    let qkv_fp8_ok = packed
                        .map(|p| {
                            fp8_gemm_f32(
                                &p.qkv_w,
                                d_norm_ptr,
                                d_qkv_or_mlp_ptr,
                                (VIT_QKV_DIM as i32, n_i32, VIT_HIDDEN_SIZE as i32),
                            )
                        })
                        .transpose()?
                        .unwrap_or(false);
                    if !qkv_fp8_ok {
                        self.gemm_bf16_f32_fast(
                            stream,
                            blk.qkv_w.device_ptr(),
                            d_norm_ptr,
                            d_qkv_or_mlp_ptr,
                            (VIT_QKV_DIM as i32, n_i32, VIT_HIDDEN_SIZE as i32),
                        )?;
                    }
                    self.launch_add_bias_residual(
                        stream,
                        d_qkv_or_mlp_ptr,
                        blk.qkv_b.device_ptr(),
                        0,
                        d_qkv_or_mlp_ptr,
                        (n_i32, VIT_QKV_DIM as i32),
                    )?;
                    self.launch_f32_to_bf16(
                        stream,
                        d_qkv_or_mlp_ptr,
                        d_bf16_ptr,
                        total_patches * VIT_QKV_DIM,
                    )?;

                    self.launch_v9_2d_rope_attn_tc_bf16(
                        stream,
                        d_bf16_ptr,
                        (d_cos_ptr, d_sin_ptr),
                        d_cu_seqlens_ptr,
                        d_attn_or_proj_ptr,
                        (num_segs_i32, n_i32),
                    )?;

                    let proj_fp8_ok = packed
                        .map(|p| {
                            fp8_gemm_bf16(
                                &p.proj_w,
                                d_attn_or_proj_ptr,
                                d_bf16_ptr,
                                (VIT_HIDDEN_SIZE as i32, n_i32, VIT_HIDDEN_SIZE as i32),
                            )
                        })
                        .transpose()?
                        .unwrap_or(false);
                    if !proj_fp8_ok {
                        self.gemm_bf16_bf16(
                            stream,
                            blk.proj_w.device_ptr(),
                            d_attn_or_proj_ptr,
                            d_bf16_ptr,
                            (VIT_HIDDEN_SIZE as i32, n_i32, VIT_HIDDEN_SIZE as i32),
                        )?;
                    }
                    self.launch_v9_residual_add_ln_bf16(
                        stream,
                        (d_bf16_ptr, blk.proj_b.device_ptr(), d_x_ptr, d_x_ptr),
                        (blk.norm2_w.device_ptr(), blk.norm2_b.device_ptr()),
                        d_norm_ptr,
                        (n_i32, VIT_HIDDEN_SIZE as i32),
                    )?;

                    let fc1_fp8_ok = packed
                        .map(|p| {
                            fp8_gemm_bf16(
                                &p.fc1_w,
                                d_norm_ptr,
                                d_bf16_ptr,
                                (VIT_INTERMEDIATE_SIZE as i32, n_i32, VIT_HIDDEN_SIZE as i32),
                            )
                        })
                        .transpose()?
                        .unwrap_or(false);
                    if !fc1_fp8_ok {
                        self.gemm_bf16_bf16(
                            stream,
                            blk.fc1_w.device_ptr(),
                            d_norm_ptr,
                            d_bf16_ptr,
                            (VIT_INTERMEDIATE_SIZE as i32, n_i32, VIT_HIDDEN_SIZE as i32),
                        )?;
                    }
                    self.launch_v9_bias_gelu_bf16(
                        stream,
                        d_bf16_ptr,
                        blk.fc1_b.device_ptr(),
                        d_bf16_ptr,
                        (n_i32, VIT_INTERMEDIATE_SIZE as i32),
                        true,
                    )?;
                    let fc2_fp8_ok = packed
                        .map(|p| {
                            fp8_gemm_bf16(
                                &p.fc2_w,
                                d_bf16_ptr,
                                d_attn_or_proj_ptr,
                                (VIT_HIDDEN_SIZE as i32, n_i32, VIT_INTERMEDIATE_SIZE as i32),
                            )
                        })
                        .transpose()?
                        .unwrap_or(false);
                    if !fc2_fp8_ok {
                        self.gemm_bf16_bf16(
                            stream,
                            blk.fc2_w.device_ptr(),
                            d_bf16_ptr,
                            d_attn_or_proj_ptr,
                            (VIT_HIDDEN_SIZE as i32, n_i32, VIT_INTERMEDIATE_SIZE as i32),
                        )?;
                    }
                }

                let last_blk = self
                    .blocks
                    .last()
                    .expect("VisionEncoderGpu always has VIT_DEPTH blocks");
                self.launch_v9_residual_add_ln_bf16(
                    stream,
                    (d_attn_or_proj_ptr, last_blk.fc2_b.device_ptr(), d_x_ptr, 0),
                    (
                        self.merger.norm_w.device_ptr(),
                        self.merger.norm_b.device_ptr(),
                    ),
                    d_norm_ptr,
                    (n_i32, VIT_HIDDEN_SIZE as i32),
                )?;
                let m1_fp8_ok = self
                    .fp8
                    .as_ref()
                    .map(|p| {
                        fp8_gemm_bf16(
                            &p.merger_fc1_w,
                            d_norm_ptr,
                            d_bf16_ptr,
                            (
                                VIT_MERGER_HIDDEN_SIZE as i32,
                                m_merged_i32,
                                VIT_MERGER_HIDDEN_SIZE as i32,
                            ),
                        )
                    })
                    .transpose()?
                    .unwrap_or(false);
                if !m1_fp8_ok {
                    self.gemm_bf16_bf16(
                        stream,
                        self.merger.fc1_w.device_ptr(),
                        d_norm_ptr,
                        d_bf16_ptr,
                        (
                            VIT_MERGER_HIDDEN_SIZE as i32,
                            m_merged_i32,
                            VIT_MERGER_HIDDEN_SIZE as i32,
                        ),
                    )?;
                }
                self.launch_v9_bias_gelu_bf16(
                    stream,
                    d_bf16_ptr,
                    self.merger.fc1_b.device_ptr(),
                    d_bf16_ptr,
                    (m_merged_i32, VIT_MERGER_HIDDEN_SIZE as i32),
                    false,
                )?;
                let m2_fp8_ok = self
                    .fp8
                    .as_ref()
                    .map(|p| {
                        fp8_gemm_f32(
                            &p.merger_fc2_w,
                            d_bf16_ptr,
                            d_out_ptr,
                            (
                                VIT_OUT_HIDDEN_SIZE as i32,
                                m_merged_i32,
                                VIT_MERGER_HIDDEN_SIZE as i32,
                            ),
                        )
                    })
                    .transpose()?
                    .unwrap_or(false);
                if !m2_fp8_ok {
                    self.gemm_bf16_f32_fast(
                        stream,
                        self.merger.fc2_w.device_ptr(),
                        d_bf16_ptr,
                        d_out_ptr,
                        (
                            VIT_OUT_HIDDEN_SIZE as i32,
                            m_merged_i32,
                            VIT_MERGER_HIDDEN_SIZE as i32,
                        ),
                    )?;
                }
                self.launch_add_bias_residual(
                    stream,
                    d_out_ptr,
                    self.merger.fc2_b.device_ptr(),
                    0,
                    d_out_ptr,
                    (m_merged_i32, VIT_OUT_HIDDEN_SIZE as i32),
                )?;
            }

            if let Some(slot) = used_uma_slot {
                if let Some(ref ev) = scratch.uma_slot_events[slot] {
                    unsafe {
                        ev.record_on_raw(stream)?;
                    }
                    scratch.uma_slot_in_flight[slot] = true;
                }
            } else {
                if let Some(ref compute_done) = scratch.compute_done_event {
                    unsafe {
                        compute_done.record_on_raw(stream)?;
                    }
                }
                scratch.h2d_in_flight = true;
            }
            Ok(total_merged)
        }

        fn launch_f32_to_bf16(
            &self,
            stream: *mut c_void,
            src: u64,
            dst: u64,
            total: usize,
        ) -> anyhow::Result<()> {
            let mut p_src = src;
            let mut p_dst = dst;
            let mut total_i32 = total as i32;
            let mut args: [*mut c_void; 3] = [
                ptr::from_mut(&mut p_src).cast(),
                ptr::from_mut(&mut p_dst).cast(),
                ptr::from_mut(&mut total_i32).cast(),
            ];
            let grid_x = total.div_ceil(256) as u32;
            unsafe {
                self.kernels
                    .f32_to_bf16_vec
                    .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut args)?;
            }
            Ok(())
        }

        fn launch_add_bias_residual(
            &self,
            stream: *mut c_void,
            src: u64,
            bias: u64,
            residual: u64,
            dst: u64,
            dims: (i32, i32),
        ) -> anyhow::Result<()> {
            let mut p_src = src;
            let mut p_bias = bias;
            let mut p_res = residual;
            let mut p_dst = dst;
            let (mut m, mut n_out) = dims;
            let mut args: [*mut c_void; 6] = [
                ptr::from_mut(&mut p_src).cast(),
                ptr::from_mut(&mut p_bias).cast(),
                ptr::from_mut(&mut p_res).cast(),
                ptr::from_mut(&mut p_dst).cast(),
                ptr::from_mut(&mut m).cast(),
                ptr::from_mut(&mut n_out).cast(),
            ];
            let grid_x = ((m as usize) * (n_out as usize)).div_ceil(256) as u32;
            unsafe {
                self.kernels.vit_add_bias_residual_f32.launch(
                    (grid_x, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }
            Ok(())
        }

        fn launch_v9_pos_embed_interp_bf16(
            &self,
            stream: *mut c_void,
            grid_thw: u64,
            img_patch_offsets: u64,
            hidden_bf16: u64,
            counts: (i32, i32),
        ) -> anyhow::Result<()> {
            let func = self
                .kernels
                .v9
                .vit_pos_embed_interp_bf16_sm120
                .as_ref()
                .expect("verified by using_v9_pure_bf16_kernels");
            let mut p_pos = self.pos_embed_bf16.device_ptr();
            let mut p_grid = grid_thw;
            let mut p_off = img_patch_offsets;
            let mut p_bias = self.patch_embed_b.device_ptr();
            let mut p_hid = hidden_bf16;
            let (mut num_imgs, mut n) = counts;
            let mut add_inplace = 1i32;
            let mut args: [*mut c_void; 8] = [
                ptr::from_mut(&mut p_pos).cast(),
                ptr::from_mut(&mut p_grid).cast(),
                ptr::from_mut(&mut p_off).cast(),
                ptr::from_mut(&mut p_bias).cast(),
                ptr::from_mut(&mut p_hid).cast(),
                ptr::from_mut(&mut num_imgs).cast(),
                ptr::from_mut(&mut n).cast(),
                ptr::from_mut(&mut add_inplace).cast(),
            ];
            unsafe {
                func.launch((n as u32, 1, 1), (128, 1, 1), 0, stream, &mut args)?;
            }
            Ok(())
        }

        fn launch_v9_residual_add_ln_bf16(
            &self,
            stream: *mut c_void,
            src_bias_res: (u64, u64, u64, u64),
            ln_wb: (u64, u64),
            ln_out: u64,
            dims: (i32, i32),
        ) -> anyhow::Result<()> {
            let func = self
                .kernels
                .v9
                .vit_residual_add_ln_bf16_sm120
                .as_ref()
                .expect("verified by using_v9_pure_bf16_kernels");
            let (mut p_src, mut p_bias, mut p_res, mut p_res_out) = src_bias_res;
            let (mut p_ln_w, mut p_ln_b) = ln_wb;
            let mut p_ln_out = ln_out;
            let (mut n, mut d) = dims;
            let mut eps = VIT_LAYER_NORM_EPS;
            let mut args: [*mut c_void; 10] = [
                ptr::from_mut(&mut p_src).cast(),
                ptr::from_mut(&mut p_bias).cast(),
                ptr::from_mut(&mut p_res).cast(),
                ptr::from_mut(&mut p_res_out).cast(),
                ptr::from_mut(&mut p_ln_w).cast(),
                ptr::from_mut(&mut p_ln_b).cast(),
                ptr::from_mut(&mut p_ln_out).cast(),
                ptr::from_mut(&mut n).cast(),
                ptr::from_mut(&mut d).cast(),
                ptr::from_mut(&mut eps).cast(),
            ];
            unsafe {
                func.launch((n as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)?;
            }
            Ok(())
        }

        fn launch_v9_2d_rope_attn_tc_bf16(
            &self,
            stream: *mut c_void,
            qkv_bf16: u64,
            rope_cos_sin: (u64, u64),
            cu_seqlens: u64,
            attn_out_bf16: u64,
            counts: (i32, i32),
        ) -> anyhow::Result<()> {
            let func = self
                .kernels
                .v9
                .vit_2d_rope_attn_tc_bf16_sm120
                .as_ref()
                .expect("verified by using_v9_pure_bf16_kernels");
            let mut p_qkv = qkv_bf16;
            let (mut p_cos, mut p_sin) = rope_cos_sin;
            let mut p_cu = cu_seqlens;
            let mut p_out = attn_out_bf16;
            let (mut num_imgs_v, mut n_v) = counts;
            let mut args: [*mut c_void; 7] = [
                ptr::from_mut(&mut p_qkv).cast(),
                ptr::from_mut(&mut p_cos).cast(),
                ptr::from_mut(&mut p_sin).cast(),
                ptr::from_mut(&mut p_cu).cast(),
                ptr::from_mut(&mut p_out).cast(),
                ptr::from_mut(&mut num_imgs_v).cast(),
                ptr::from_mut(&mut n_v).cast(),
            ];
            let grid = vit_tc_attn_grid(n_v as usize);
            unsafe {
                func.launch(grid, (128, 1, 1), 0, stream, &mut args)?;
            }
            Ok(())
        }

        fn launch_v9_bias_gelu_bf16(
            &self,
            stream: *mut c_void,
            src: u64,
            bias: u64,
            dst: u64,
            dims: (i32, i32),
            use_tanh: bool,
        ) -> anyhow::Result<()> {
            let func = self
                .kernels
                .v9
                .vit_bias_gelu_bf16_sm120
                .as_ref()
                .expect("verified by using_v9_pure_bf16_kernels");
            let mut p_src = src;
            let mut p_bias = bias;
            let mut p_dst = dst;
            let (mut m, mut n_out) = dims;
            let mut tanh_arg = i32::from(use_tanh);
            let mut args: [*mut c_void; 6] = [
                ptr::from_mut(&mut p_src).cast(),
                ptr::from_mut(&mut p_bias).cast(),
                ptr::from_mut(&mut p_dst).cast(),
                ptr::from_mut(&mut m).cast(),
                ptr::from_mut(&mut n_out).cast(),
                ptr::from_mut(&mut tanh_arg).cast(),
            ];
            let grid = vit_bias_gelu_bf16_grid(m as usize, n_out as usize);
            unsafe {
                func.launch(grid, (256, 1, 1), 0, stream, &mut args)?;
            }
            Ok(())
        }
    }

    fn ensure_device_buf<'a>(
        slot: &'a mut Option<DeviceBuffer>,
        backend: &CudaBackend,
        needed_bytes: usize,
    ) -> anyhow::Result<&'a mut DeviceBuffer> {
        let needs_alloc = slot.as_ref().is_none_or(|buf| buf.bytes() < needed_bytes);
        if needs_alloc {
            let prev = slot.as_ref().map_or(0, DeviceBuffer::bytes);
            let grown = needed_bytes
                .max(prev.saturating_add(prev / 2))
                .div_ceil(2 * 1024 * 1024)
                * (2 * 1024 * 1024);
            *slot = Some(backend.alloc_device_bytes_raw(grown.max(needed_bytes))?);
        }
        Ok(slot.as_mut().expect("device buffer slot initialized"))
    }

    fn ensure_pinned_buf<'a>(
        slot: &'a mut Option<PinnedHostBuffer>,
        backend: &CudaBackend,
        needed_bytes: usize,
    ) -> anyhow::Result<&'a mut PinnedHostBuffer> {
        let needs_alloc = slot.as_ref().is_none_or(|buf| buf.len() < needed_bytes);
        if needs_alloc {
            *slot = Some(backend.alloc_pinned_host_bytes(needed_bytes)?);
        }
        Ok(slot.as_mut().expect("pinned host buffer slot initialized"))
    }

    #[inline]
    fn f32_slice_as_bytes_mut(values: &mut [f32]) -> &mut [u8] {
        unsafe {
            std::slice::from_raw_parts_mut(
                values.as_mut_ptr().cast::<u8>(),
                std::mem::size_of_val(values),
            )
        }
    }

    fn download_f32(d_buf: &DeviceBuffer, dst: &mut [f32]) -> anyhow::Result<()> {
        d_buf.copy_to_host(f32_slice_as_bytes_mut(dst))?;
        Ok(())
    }

    fn is_visual_tensor(name: &str) -> bool {
        name.starts_with("model.visual.") || name.starts_with("visual.")
    }

    fn lookup_visual_entry<'a>(
        index: &'a BTreeMap<String, VisualShardEntry>,
        suffix: &str,
    ) -> anyhow::Result<&'a VisualShardEntry> {
        let full = format!("model.visual.{suffix}");
        if let Some(entry) = index.get(&full) {
            return Ok(entry);
        }
        let alt = format!("visual.{suffix}");
        if let Some(entry) = index.get(&alt) {
            return Ok(entry);
        }
        bail!("missing visual tensor `{full}` in checkpoint")
    }

    fn index_visual_tensors(
        checkpoint_dir: &Path,
    ) -> anyhow::Result<BTreeMap<String, VisualShardEntry>> {
        let index_path = checkpoint_dir.join("model.safetensors.index.json");
        let shard_paths: Vec<PathBuf> = if index_path.is_file() {
            let raw = std::fs::read(&index_path)
                .with_context(|| format!("failed to read {}", index_path.display()))?;
            let parsed: IndexFile = serde_json::from_slice(&raw)
                .with_context(|| format!("failed to parse {}", index_path.display()))?;
            let mut shards = BTreeSet::new();
            for (tensor_name, shard_file) in &parsed.weight_map {
                if is_visual_tensor(tensor_name) {
                    shards.insert(checkpoint_dir.join(shard_file));
                }
            }
            if shards.is_empty() {
                bail!(
                    "no `model.visual.*` tensors listed in {}",
                    index_path.display()
                );
            }
            shards.into_iter().collect()
        } else {
            let mut shards = Vec::new();
            for entry in std::fs::read_dir(checkpoint_dir).with_context(|| {
                format!(
                    "failed to list checkpoint directory {}",
                    checkpoint_dir.display()
                )
            })? {
                let path = entry?.path();
                if path.is_file()
                    && path.extension().and_then(|e| e.to_str()) == Some("safetensors")
                {
                    shards.push(path);
                }
            }
            shards.sort();
            if shards.is_empty() {
                bail!(
                    "no .safetensors shards found in {}",
                    checkpoint_dir.display()
                );
            }
            shards
        };

        let mut entries = BTreeMap::new();
        for shard_path in shard_paths {
            let mut file = File::open(&shard_path)
                .with_context(|| format!("failed to open shard {}", shard_path.display()))?;
            let mut len_buf = [0u8; 8];
            file.read_exact(&mut len_buf).with_context(|| {
                format!("failed to read safetensors header length from {}", shard_path.display())
            })?;
            let header_len = u64::from_le_bytes(len_buf) as usize;
            let mut header_bytes = vec![0u8; header_len];
            file.read_exact(&mut header_bytes).with_context(|| {
                format!("failed to read safetensors JSON header from {}", shard_path.display())
            })?;
            let data_base = 8u64 + (header_len as u64);

            let raw_map: serde_json::Map<String, serde_json::Value> =
                serde_json::from_slice(&header_bytes).with_context(|| {
                    format!("invalid safetensors JSON header in {}", shard_path.display())
                })?;

            for (name, value) in raw_map {
                if name == "__metadata__" || !is_visual_tensor(&name) {
                    continue;
                }
                let meta: RawTensorMeta = serde_json::from_value(value)
                    .with_context(|| format!("invalid tensor header for `{name}`"))?;
                let [rel_start, rel_end] = meta.data_offsets;
                if rel_start > rel_end {
                    bail!("tensor `{name}` has inverted data_offsets [{rel_start}, {rel_end}]");
                }
                entries.insert(
                    name,
                    VisualShardEntry {
                        shard_path: shard_path.clone(),
                        file_offset: data_base + (rel_start as u64),
                        byte_len: rel_end - rel_start,
                        dtype: meta.dtype,
                    },
                );
            }
        }

        if entries.is_empty() {
            bail!(
                "no `model.visual.*` tensors found in {}",
                checkpoint_dir.display()
            );
        }
        Ok(entries)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageFormat, Rgb, RgbImage};
    use std::io::Cursor;

    fn f32_to_bf16_bits(v: f32) -> u16 {
        (v.to_bits() >> 16) as u16
    }

    fn encode_test_png(img: &RgbImage) -> Vec<u8> {
        let mut cursor = Cursor::new(Vec::new());
        img.write_to(&mut cursor, ImageFormat::Png)
            .expect("PNG encoding failed");
        cursor.into_inner()
    }

    #[test]
    fn vit_fp8_arena_owns_each_original_matrix_and_scale_once_in_kernel_order() {
        let slots = vit_fp8_slots(VIT_DEPTH).unwrap();
        let specs = vit_tensor_specs()
            .into_iter()
            .filter(|s| {
                s.name.ends_with(".weight")
                    && (s.name.contains(".attn.")
                        || s.name.contains(".mlp.")
                        || s.name.contains(".merger.linear_fc"))
            })
            .collect::<Vec<_>>();
        assert_eq!(slots.len(), 110);
        assert_eq!(slots.len(), specs.len());
        let mut end = 0;
        for (slot, spec) in slots.iter().zip(&specs) {
            assert_eq!(slot.elems, spec.num_elems, "{}", spec.name);
            assert_eq!(slot.data, end);
            assert_eq!(slot.data % 256, 0);
            assert_eq!(slot.scale % 256, 0);
            assert!(slot.data + slot.elems <= slot.scale);
            assert!(slot.scale + size_of::<f32>() <= slot.end());
            end = slot.end();
        }
        assert_eq!(end, specs.iter().map(|s| s.num_elems + 256).sum::<usize>());
        for depth in [0, VIT_DEPTH + 1, usize::MAX] {
            assert!(vit_fp8_slots(depth).is_none());
        }
    }

    #[test]
    fn vision_precision_preserves_sensitive_blocks_and_respects_opt_out() {
        use qwen4_core::HardwareProfile;
        let pro = HardwareProfile::rtx_pro_6000();
        let start = first_vit_fp8_block(&pro);
        assert_eq!(start, 3);
        let slots = vit_fp8_slots(VIT_DEPTH - start).unwrap();
        assert_eq!(slots.len(), (VIT_DEPTH - start) * 4 + 2);
        assert!(!use_vit_dynamic_fp8(None));
        assert!(!use_vit_dynamic_fp8(Some(start)));
        for other in [HardwareProfile::rtx_5090(), HardwareProfile::gb10_spark()] {
            assert_eq!(first_vit_fp8_block(&other), 0);
            assert!(use_vit_dynamic_fp8(Some(0)));
        }
    }

    #[test]
    fn vit_fp8_arena_fallback_preserves_other_cards_and_fragmented_allocations() {
        use qwen4_core::HardwareProfile;
        let pro = HardwareProfile::rtx_pro_6000();
        let bytes = vit_fp8_slots(VIT_DEPTH).unwrap().last().unwrap().end();
        assert_eq!(reserve_vit_fp8_arena(&pro, bytes, Some), Some(bytes));
        assert!(reserve_vit_fp8_arena::<usize>(&pro, bytes, |_| None).is_none());
        for other in [HardwareProfile::rtx_5090(), HardwareProfile::gb10_spark()] {
            assert!(reserve_vit_fp8_arena::<usize>(&other, bytes, |_| panic!()).is_none());
        }
    }

    #[test]
    fn vit_fp8_pack_never_publishes_after_a_failed_launch_or_failed_stream_wait() {
        use std::cell::RefCell;
        for fail_at in [None, Some(0), Some(1), Some(2)] {
            for wait_ok in [true, false] {
                let order = RefCell::new(Vec::new());
                let done = run_vit_fp8_uploads(
                    &[0, 1, 2],
                    |&i| {
                        order.borrow_mut().push(i);
                        if Some(i) == fail_at { Err("kernel") } else { Ok(()) }
                    },
                    || {
                        order.borrow_mut().push(99);
                        if wait_ok { Ok(()) } else { Err("wait") }
                    },
                );
                let mut expected = (0..=fail_at.unwrap_or(2)).collect::<Vec<_>>();
                expected.push(99);
                assert_eq!(order.into_inner(), expected);
                assert_eq!(done, match (fail_at, wait_ok) {
                    (Some(_), _) => Err("kernel"),
                    (None, false) => Err("wait"),
                    (None, true) => Ok(()),
                });
            }
        }
    }

    #[test]
    fn vit_full_arena_includes_both_rotary_tables_and_all_aligned_offsets() {
        assert_eq!(vit_prewarm_bytes(0, true), Some(0));
        assert_eq!(vit_prewarm_bytes(usize::MAX, true), None);
        assert_eq!(vit_prewarm_bytes(16_384, false), Some(104_923_136));
        let reserved = vit_prewarm_bytes(16_384, true).unwrap();
        assert_eq!(reserved, 105_447_680);
        for count in [4, 64, 256, 4096, 8192, 16384] {
            let maximum = vit_prewarm_bytes(count, true).unwrap();
            for images in [1, count / 4] {
                let packed = VitPackedInputLayout::compute(count, count / 4 + 1, images, false);
                assert!(maximum >= packed.total_bytes);
                assert!(reserved >= maximum);
            }
        }
    }

    #[test]
    fn vit_input_accepts_only_complete_reservations_and_keeps_reusable_larger_buffers() {
        let mut existing: Option<usize> = None;
        take_vit_reservation(&mut existing, Some(7), 8, |b| *b);
        assert_eq!(existing, None);
        take_vit_reservation(&mut existing, Some(9), 8, |b| *b);
        assert_eq!(existing, Some(9));
        take_vit_reservation(&mut existing, Some(8), 8, |b| *b);
        assert_eq!(existing, Some(9));
        take_vit_reservation(&mut existing, None, 10, |b| *b);
        assert_eq!(existing, Some(9));
        take_vit_reservation(&mut existing, Some(10), 10, |b| *b);
        assert_eq!(existing, Some(10));
    }

    #[test]
    fn smart_resize_preserves_aspect_ratio_and_factor_alignment() {
        let (h, w) = smart_resize(
            1080,
            1920,
            VIT_SMART_RESIZE_FACTOR,
            VIT_DEFAULT_MIN_PIXELS,
            VIT_DEFAULT_MAX_PIXELS,
        );
        assert_eq!(h % 32, 0);
        assert_eq!(w % 32, 0);
        assert!((h as u64) * (w as u64) <= VIT_DEFAULT_MAX_PIXELS);
        assert_eq!((h, w), (768, 1344));

        let (sh, sw) = smart_resize(
            64,
            64,
            VIT_SMART_RESIZE_FACTOR,
            VIT_DEFAULT_MIN_PIXELS,
            VIT_DEFAULT_MAX_PIXELS,
        );
        assert_eq!((sh, sw), (256, 256));

        let (mh, mw) = smart_resize(
            512,
            384,
            VIT_SMART_RESIZE_FACTOR,
            VIT_DEFAULT_MIN_PIXELS,
            VIT_DEFAULT_MAX_PIXELS,
        );
        assert_eq!((mh, mw), (512, 384));
    }

    #[test]
    fn preprocess_image_bytes_exact_merge_block_order_and_normalization() {
        let mut img = RgbImage::new(64, 64);
        for y in 0..64u32 {
            for x in 0..64u32 {
                let pr = (y / 16) as u8;
                let pc = (x / 16) as u8;
                img.put_pixel(x, y, Rgb([pr * 60, pc * 60, 255]));
            }
        }
        let png = encode_test_png(&img);
        let prep = preprocess_image_bytes(&png, 64 * 64).expect("preprocess failed");

        assert_eq!(prep.grid_thw, (1, 4, 4));
        assert_eq!(prep.num_patches, 16);
        assert_eq!(prep.num_merged_tokens, 4);
        assert_eq!(prep.patches_f32.len(), 16 * VIT_PATCH_DIM);
        assert_eq!(prep.rope_cos.len(), 16 * VIT_ROPE_HALF_DIM);
        assert_eq!(prep.rope_sin.len(), 16 * VIT_ROPE_HALF_DIM);

        let mut idx = 0usize;
        for bh in 0..2 {
            for bw in 0..2 {
                for mh in 0..2 {
                    for mw in 0..2 {
                        let pr = bh * 2 + mh;
                        let pc = bw * 2 + mw;
                        let exp_r = ((pr * 60) as f32 / 255.0 - 0.5) / 0.5;
                        let exp_g = ((pc * 60) as f32 / 255.0 - 0.5) / 0.5;
                        let exp_b = 1.0_f32;
                        let patch = &prep.patches_f32[idx * VIT_PATCH_DIM..(idx + 1) * VIT_PATCH_DIM];

                        assert!((patch[0] - exp_r).abs() < 1e-5);
                        assert!((patch[256] - exp_r).abs() < 1e-5);
                        assert!((patch[512] - exp_g).abs() < 1e-5);
                        assert!((patch[768] - exp_g).abs() < 1e-5);
                        assert!((patch[1024] - exp_b).abs() < 1e-5);
                        assert!((patch[1280] - exp_b).abs() < 1e-5);
                        idx += 1;
                    }
                }
            }
        }
    }

    #[test]
    fn load_image_from_url_handles_data_uri_local_file_and_rejects_http() {
        let mut img = RgbImage::new(32, 32);
        img.put_pixel(0, 0, Rgb([10, 20, 30]));
        let png = encode_test_png(&img);
        let b64 = BASE64_STANDARD.encode(&png);
        let data_uri = format!("data:image/png;base64,{b64}");

        let from_data = load_image_from_url(&data_uri).expect("data URI decode failed");
        assert_eq!(from_data, png);

        let allow_dir = std::env::temp_dir().join(format!(
            "qwen4_vision_allow_dir_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&allow_dir).expect("create allow dir");
        let tmp_path = allow_dir.join("sample.png");
        std::fs::write(&tmp_path, &png).expect("write temp png failed");

        let allow_policy = VisionUrlPolicy {
            allow_local_files: true,
            allowed_local_dirs: vec![allow_dir.clone()],
            ..VisionUrlPolicy::default()
        };
        let from_path = load_image_from_url_with_policy(tmp_path.to_str().unwrap(), &allow_policy)
            .expect("allowlisted local path failed");
        assert_eq!(from_path, png);

        let file_url = format!("file://{}", tmp_path.display());
        let from_file_url = load_image_from_url_with_policy(&file_url, &allow_policy)
            .expect("allowlisted file:// URL failed");
        assert_eq!(from_file_url, png);

        let no_dirs_policy = VisionUrlPolicy {
            allow_local_files: true,
            allowed_local_dirs: Vec::new(),
            ..VisionUrlPolicy::default()
        };
        assert!(load_image_from_url_with_policy(&file_url, &no_dirs_policy).is_err());

        let outside_path = std::env::temp_dir().join(format!(
            "qwen4_vision_outside_{}.png",
            std::process::id()
        ));
        std::fs::write(&outside_path, &png).expect("write outside png");
        let traversal = format!("file://{}/../{}", allow_dir.display(), outside_path.file_name().unwrap().to_string_lossy());
        assert!(load_image_from_url_with_policy(&traversal, &allow_policy).is_err());
        let _ = std::fs::remove_file(&outside_path);
        let _ = std::fs::remove_file(&tmp_path);
        let _ = std::fs::remove_dir(&allow_dir);

        let http_err = load_image_from_url("https://example.com/cat.png").unwrap_err();
        assert!(http_err.to_string().contains("unsupported image URL scheme"));

        let bad_mime = load_image_from_url("data:text/plain;base64,SGVsbG8=").unwrap_err();
        assert!(bad_mime.to_string().contains("unsupported data URI media type"));
    }

    #[test]
    fn tdd_file_url_and_local_path_rejected_by_default_policy() {
        let mut img = RgbImage::new(32, 32);
        img.put_pixel(0, 0, Rgb([10, 20, 30]));
        let png = encode_test_png(&img);
        let tmp_path = std::env::temp_dir().join(format!(
            "qwen4_vision_default_reject_{}.png",
            std::process::id()
        ));
        std::fs::write(&tmp_path, &png).expect("write temp png failed");

        let default_policy = VisionUrlPolicy::default();
        let file_url = format!("file://{}", tmp_path.display());
        let file_err = load_image_from_url_with_policy(&file_url, &default_policy);
        let bare_err = load_image_from_url_with_policy(tmp_path.to_str().unwrap(), &default_policy);
        let _ = std::fs::remove_file(&tmp_path);

        assert!(
            file_err.is_err(),
            "file:// URL must be rejected under default VisionUrlPolicy"
        );
        assert!(
            bare_err.is_err(),
            "bare local path must be rejected under default VisionUrlPolicy"
        );
    }

    #[test]
    fn interpolate_pos_embed_identity_at_48x48_and_bilinear_corners() {
        let mut table = vec![0u16; VIT_NUM_POS_EMBED * VIT_HIDDEN_SIZE];
        for r in 0..VIT_POS_GRID_SIZE {
            for c in 0..VIT_POS_GRID_SIZE {
                let base = (r * VIT_POS_GRID_SIZE + c) * VIT_HIDDEN_SIZE;
                table[base] = f32_to_bf16_bits(r as f32);
                table[base + 1] = f32_to_bf16_bits(c as f32);
            }
        }

        let full = interpolate_pos_embed(&table, (1, 48, 48));
        assert_eq!(full.len(), 48 * 48 * VIT_HIDDEN_SIZE);
        let mut idx = 0usize;
        for bh in 0..24 {
            for bw in 0..24 {
                for mh in 0..2 {
                    for mw in 0..2 {
                        let r = (bh * 2 + mh) as f32;
                        let c = (bw * 2 + mw) as f32;
                        assert!((full[idx * VIT_HIDDEN_SIZE] - r).abs() < 1e-4);
                        assert!((full[idx * VIT_HIDDEN_SIZE + 1] - c).abs() < 1e-4);
                        idx += 1;
                    }
                }
            }
        }

        let small = interpolate_pos_embed(&table, (1, 2, 2));
        assert_eq!(small.len(), 4 * VIT_HIDDEN_SIZE);
        let expected_corners = [(0.0, 0.0), (0.0, 47.0), (47.0, 0.0), (47.0, 47.0)];
        for (i, &(er, ec)) in expected_corners.iter().enumerate() {
            assert!((small[i * VIT_HIDDEN_SIZE] - er).abs() < 1e-4);
            assert!((small[i * VIT_HIDDEN_SIZE + 1] - ec).abs() < 1e-4);
        }

        let mid = interpolate_pos_embed(&table, (1, 4, 4));
        let p1 = &mid[VIT_HIDDEN_SIZE..2 * VIT_HIDDEN_SIZE];
        assert!((p1[0] - 0.0).abs() < 1e-4);
        assert!((p1[1] - (47.0 / 3.0)).abs() < 0.05);
    }

    #[test]
    fn compute_vit_2d_rope_matches_merge_block_order_and_frequencies() {
        let (cos_tbl, sin_tbl) = compute_vit_2d_rope((1, 4, 4));
        assert_eq!(cos_tbl.len(), 16 * VIT_ROPE_HALF_DIM);
        assert_eq!(sin_tbl.len(), 16 * VIT_ROPE_HALF_DIM);

        for d in 0..VIT_ROPE_HALF_DIM {
            assert!((cos_tbl[d] - 1.0).abs() < 1e-6);
            assert!(sin_tbl[d].abs() < 1e-6);
        }

        let p4_cos = &cos_tbl[4 * VIT_ROPE_HALF_DIM..5 * VIT_ROPE_HALF_DIM];
        let p4_sin = &sin_tbl[4 * VIT_ROPE_HALF_DIM..5 * VIT_ROPE_HALF_DIM];
        for d in 0..VIT_ROPE_AXIS_DIM {
            assert!((p4_cos[d] - 1.0).abs() < 1e-6);
            assert!(p4_sin[d].abs() < 1e-6);
        }
        for i in 0..VIT_ROPE_AXIS_DIM {
            let angle = 2.0 / VIT_ROPE_THETA.powf((2 * i) as f64 / (VIT_ROPE_HALF_DIM as f64));
            assert!((p4_cos[VIT_ROPE_AXIS_DIM + i] - angle.cos() as f32).abs() < 1e-5);
            assert!((p4_sin[VIT_ROPE_AXIS_DIM + i] - angle.sin() as f32).abs() < 1e-5);
        }

        for (&c, &s) in cos_tbl.iter().zip(sin_tbl.iter()) {
            assert!((c * c + s * s - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn vit_bundled_tensor_specs_cover_all_333_tensors_and_flat_header_detection() {
        let specs = vit_tensor_specs();
        assert_eq!(specs.len(), 333);
        assert_eq!(specs[0].name, "model.visual.pos_embed.weight");
        assert_eq!(specs[0].num_elems, VIT_NUM_POS_EMBED * VIT_HIDDEN_SIZE);

        let mut layout = qwen4_weights::FlatImageLayout::new();
        for spec in &specs {
            layout.reserve(
                spec.name.clone(),
                spec.byte_len(),
                vec![spec.num_elems],
                qwen4_weights::FlatDType::Bf16,
                1.0,
            );
        }
        let header = qwen4_weights::FlatImageHeader {
            version: 1,
            precision: "nvfp4-dense".to_string(),
            data_offset: qwen4_weights::FLAT_DATA_ALIGN as u64,
            data_len: layout.padded_data_len() as u64,
            checksum_fnv1a64: 0,
            tensors: layout.tensors().to_vec(),
        };
        assert!(flat_header_has_vision(&header));

        let legacy_header = qwen4_weights::FlatImageHeader {
            version: 1,
            precision: "nvfp4-dense".to_string(),
            data_offset: qwen4_weights::FLAT_DATA_ALIGN as u64,
            data_len: 4096,
            checksum_fnv1a64: 0,
            tensors: Vec::new(),
        };
        assert!(!flat_header_has_vision(&legacy_header));

        assert_eq!(
            vit_attn_launch_config(100, true),
            ((16, 13, 1), (256, 1, 1))
        );
        assert_eq!(
            vit_attn_launch_config(100, false),
            ((16, 100, 1), (128, 1, 1))
        );
    }

    #[test]
    fn parallel_multi_photo_preprocessing_matches_sequential_bit_for_bit_and_handles_edge_cases() {
        fn make_distinct_png(width: u32, height: u32, seed: u8) -> Vec<u8> {
            let mut img = RgbImage::new(width, height);
            for y in 0..height {
                for x in 0..width {
                    let r = ((x.wrapping_mul(7) ^ y.wrapping_mul(13)) as u8).wrapping_add(seed);
                    let g = ((x.wrapping_mul(3) + y.wrapping_mul(11)) as u8)
                        .wrapping_add(seed.wrapping_mul(3));
                    let b = ((x ^ y) as u8).wrapping_add(seed.wrapping_mul(5));
                    img.put_pixel(x, y, Rgb([r, g, b]));
                }
            }
            encode_test_png(&img)
        }

        fn assert_preprocessed_bit_identical(a: &PreprocessedImage, b: &PreprocessedImage) {
            assert_eq!(a.content_hash, b.content_hash);
            assert_eq!(a.grid_thw, b.grid_thw);
            assert_eq!(a.num_patches, b.num_patches);
            assert_eq!(a.num_merged_tokens, b.num_merged_tokens);
            assert_eq!(a.patches_f32.len(), b.patches_f32.len());
            assert!(
                a.patches_f32
                    .iter()
                    .zip(b.patches_f32.iter())
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
                "patches_f32 differed in raw f32 bits"
            );
            assert_eq!(a.rope_cos.len(), b.rope_cos.len());
            assert!(
                a.rope_cos
                    .iter()
                    .zip(b.rope_cos.iter())
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
                "rope_cos differed in raw f32 bits"
            );
            assert_eq!(a.rope_sin.len(), b.rope_sin.len());
            assert!(
                a.rope_sin
                    .iter()
                    .zip(b.rope_sin.iter())
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
                "rope_sin differed in raw f32 bits"
            );
        }

        let max_pixels = 128 * 128;
        let payloads = vec![
            make_distinct_png(64, 64, 11),
            make_distinct_png(96, 64, 37),
            make_distinct_png(64, 128, 73),
            make_distinct_png(100, 80, 149),
        ];

        let empty_bytes: Vec<Vec<u8>> = Vec::new();
        assert!(
            preprocess_images_bytes_parallel(&empty_bytes, max_pixels)
                .expect("0 images should succeed")
                .is_empty()
        );
        let empty_urls: Vec<String> = Vec::new();
        assert!(
            preprocess_image_urls_parallel(&empty_urls, max_pixels)
                .expect("0 URLs should succeed")
                .is_empty()
        );

        let single_seq = preprocess_image_bytes(&payloads[0], max_pixels).expect("seq 0");
        let single_par =
            preprocess_images_bytes_parallel(&payloads[..1], max_pixels).expect("par 1");
        assert_eq!(single_par.len(), 1);
        assert_preprocessed_bit_identical(&single_par[0], &single_seq);

        let seq_all: Vec<PreprocessedImage> = payloads
            .iter()
            .map(|p| preprocess_image_bytes(p, max_pixels).expect("seq image"))
            .collect();
        let par_all =
            preprocess_images_bytes_parallel(&payloads, max_pixels).expect("par 4 images");
        assert_eq!(par_all.len(), 4);
        for (par, seq) in par_all.iter().zip(seq_all.iter()) {
            assert_preprocessed_bit_identical(par, seq);
        }

        let data_urls: Vec<String> = payloads
            .iter()
            .map(|p| format!("data:image/png;base64,{}", BASE64_STANDARD.encode(p)))
            .collect();
        let par_urls = preprocess_image_urls_parallel(&data_urls, max_pixels).expect("par 4 URLs");
        assert_eq!(par_urls.len(), 4);
        for (par, seq) in par_urls.iter().zip(seq_all.iter()) {
            assert_preprocessed_bit_identical(par, seq);
        }

        let mut table = vec![0u16; VIT_NUM_POS_EMBED * VIT_HIDDEN_SIZE];
        for (idx, slot) in table.iter_mut().enumerate() {
            *slot = f32_to_bf16_bits(((idx % 97) as f32) * 0.25 - 12.0);
        }
        let grids: Vec<(usize, usize, usize)> = seq_all.iter().map(|img| img.grid_thw).collect();
        let mut seq_pos = Vec::new();
        for &g in &grids {
            seq_pos.extend_from_slice(&interpolate_pos_embed(&table, g));
        }
        let par_pos = interpolate_pos_embed_batch(&table, &grids);
        assert_eq!(par_pos.len(), seq_pos.len());
        assert!(
            par_pos
                .iter()
                .zip(seq_pos.iter())
                .all(|(x, y)| x.to_bits() == y.to_bits()),
            "parallel interpolate_pos_embed_batch differed in raw f32 bits"
        );
        assert!(interpolate_pos_embed_batch(&table, &[]).is_empty());

        let mut bad_payloads = payloads.clone();
        bad_payloads[2] = b"not-a-valid-image".to_vec();
        let err = preprocess_images_bytes_parallel(&bad_payloads, max_pixels).unwrap_err();
        assert!(
            err.to_string().contains("image 2"),
            "unexpected error for corrupt image 2: {err:#}"
        );

        let mut bad_urls = data_urls.clone();
        bad_urls[1] = "https://example.com/blocked.png".to_string();
        let url_err = preprocess_image_urls_parallel(&bad_urls, max_pixels).unwrap_err();
        assert!(
            url_err.to_string().contains("image 1"),
            "unexpected error for bad URL 1: {url_err:#}"
        );
    }

    #[test]
    fn content_hash_is_fast_deterministic_and_base64_handles_clean_and_whitespace_payloads() {
        let mut img_a = RgbImage::new(64, 64);
        let mut img_b = RgbImage::new(64, 64);
        for y in 0..64u32 {
            for x in 0..64u32 {
                img_a.put_pixel(x, y, Rgb([(x * 3) as u8, (y * 5) as u8, 42]));
                img_b.put_pixel(x, y, Rgb([(x * 3) as u8, (y * 5) as u8, 42]));
            }
        }
        img_b.put_pixel(31, 31, Rgb([255, 0, 0]));

        let png_a = encode_test_png(&img_a);
        let png_b = encode_test_png(&img_b);
        assert_ne!(png_a, png_b);

        let prep_a1 = preprocess_image_bytes(&png_a, 64 * 64).unwrap();
        let prep_a2 = preprocess_image_bytes(&png_a, 64 * 64).unwrap();
        let prep_b = preprocess_image_bytes(&png_b, 64 * 64).unwrap();

        assert_eq!(prep_a1.content_hash, fast_content_hash64(&png_a));
        assert_eq!(prep_a1.content_hash, prep_a2.content_hash);
        assert_ne!(prep_a1.content_hash, prep_b.content_hash);
        assert_ne!(prep_a1.content_hash, 0);

        let clean_b64 = BASE64_STANDARD.encode(&png_a);
        let clean_uri = format!("data:image/png;base64,{clean_b64}");
        let mut wrapped_b64 = String::new();
        for (i, ch) in clean_b64.chars().enumerate() {
            if i > 0 && i % 32 == 0 {
                wrapped_b64.push_str("\r\n ");
            }
            wrapped_b64.push(ch);
        }
        let wrapped_uri = format!("data:image/png;base64,{wrapped_b64}");

        assert_eq!(load_image_from_url(&clean_uri).unwrap(), png_a);
        assert_eq!(load_image_from_url(&wrapped_uri).unwrap(), png_a);
    }

    #[test]
    fn vit_packed_input_layout_single_pinned_buffer_aligns_and_packs_multi_image_batch() {
        let mut img_a = RgbImage::new(64, 64);
        let mut img_b = RgbImage::new(96, 64);
        for y in 0..64u32 {
            for x in 0..64u32 {
                img_a.put_pixel(x, y, Rgb([(x * 3) as u8, (y * 5) as u8, 42]));
            }
            for x in 0..96u32 {
                img_b.put_pixel(x, y, Rgb([(x * 2) as u8, (y * 7) as u8, 99]));
            }
        }
        let prep_a = preprocess_image_bytes(&encode_test_png(&img_a), 128 * 128).unwrap();
        let prep_b = preprocess_image_bytes(&encode_test_png(&img_b), 128 * 128).unwrap();
        let imgs: [&PreprocessedImage; 2] = [&prep_a, &prep_b];
        let total_patches = prep_a.num_patches + prep_b.num_patches;
        let cu_seqlens = vec![0_i32, prep_a.num_patches as i32, total_patches as i32];
        let pos_embed: Vec<f32> = (0..(total_patches * VIT_HIDDEN_SIZE))
            .map(|i| (i as f32) * 0.125)
            .collect();

        let layout_with_pos =
            VitPackedInputLayout::compute(total_patches, cu_seqlens.len(), imgs.len(), true);
        for off in [
            layout_with_pos.patches_offset,
            layout_with_pos.cos_offset,
            layout_with_pos.sin_offset,
            layout_with_pos.cu_seqlens_offset,
            layout_with_pos.grid_thw_offset,
            layout_with_pos.pos_embed_offset,
            layout_with_pos.total_bytes,
        ] {
            assert_eq!(
                off % VIT_PACKED_INPUT_ALIGN,
                0,
                "offset {off} not 256B aligned"
            );
        }
        assert_eq!(
            layout_with_pos.pos_embed_bytes,
            total_patches * VIT_HIDDEN_SIZE * 4
        );
        assert_eq!(layout_with_pos.grid_thw_bytes, imgs.len() * 3 * 4);

        let mut staging = vec![0xAAu8; layout_with_pos.total_bytes];
        pack_vit_inputs_into(
            &layout_with_pos,
            &imgs,
            &cu_seqlens,
            Some(&pos_embed),
            &mut staging,
        );

        let mut expected_patches = Vec::with_capacity(total_patches * VIT_PATCH_DIM);
        expected_patches.extend_from_slice(&prep_a.patches_f32);
        expected_patches.extend_from_slice(&prep_b.patches_f32);
        let packed_patches = &staging[layout_with_pos.patches_offset
            ..layout_with_pos.patches_offset + layout_with_pos.patches_bytes];
        for (i, chunk) in packed_patches.as_chunks::<4>().0.iter().enumerate() {
            let v = f32::from_le_bytes(*chunk);
            assert_eq!(
                v.to_bits(),
                expected_patches[i].to_bits(),
                "patch mismatch at {i}"
            );
        }

        let packed_cu = &staging[layout_with_pos.cu_seqlens_offset
            ..layout_with_pos.cu_seqlens_offset + layout_with_pos.cu_seqlens_bytes];
        let got_cu: Vec<i32> = packed_cu
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(i32::from_le_bytes)
            .collect();
        assert_eq!(got_cu, cu_seqlens);

        let packed_grids = &staging[layout_with_pos.grid_thw_offset
            ..layout_with_pos.grid_thw_offset + layout_with_pos.grid_thw_bytes];
        let got_grids: Vec<i32> = packed_grids
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(i32::from_le_bytes)
            .collect();
        assert_eq!(
            got_grids,
            vec![
                prep_a.grid_thw.0 as i32,
                prep_a.grid_thw.1 as i32,
                prep_a.grid_thw.2 as i32,
                prep_b.grid_thw.0 as i32,
                prep_b.grid_thw.1 as i32,
                prep_b.grid_thw.2 as i32,
            ]
        );

        let packed_pos = &staging[layout_with_pos.pos_embed_offset
            ..layout_with_pos.pos_embed_offset + layout_with_pos.pos_embed_bytes];
        for (i, chunk) in packed_pos.as_chunks::<4>().0.iter().enumerate() {
            let v = f32::from_le_bytes(*chunk);
            assert_eq!(
                v.to_bits(),
                pos_embed[i].to_bits(),
                "pos_embed mismatch at {i}"
            );
        }

        let layout_no_pos =
            VitPackedInputLayout::compute(total_patches, cu_seqlens.len(), imgs.len(), false);
        assert_eq!(layout_no_pos.pos_embed_bytes, 0);
        assert!(layout_no_pos.total_bytes < layout_with_pos.total_bytes);
        let mut staging_no_pos = vec![0u8; layout_no_pos.total_bytes];
        pack_vit_inputs_into(
            &layout_no_pos,
            &imgs,
            &cu_seqlens,
            None,
            &mut staging_no_pos,
        );
        assert_eq!(
            &staging_no_pos[layout_no_pos.grid_thw_offset
                ..layout_no_pos.grid_thw_offset + layout_no_pos.grid_thw_bytes],
            packed_grids
        );
    }

    #[test]
    fn v9_vit_img_patch_offsets_and_launch_grid_helpers() {
        let single_frame = [(1, 16, 16), (1, 20, 24)];
        assert_eq!(compute_img_patch_offsets(&single_frame), vec![0, 256, 736]);

        let multi_frame = [(2, 16, 16), (1, 8, 16)];
        assert_eq!(compute_img_patch_offsets(&multi_frame), vec![0, 512, 640]);

        assert_eq!(vit_tc_attn_grid(1), (16, 1, 1));
        assert_eq!(vit_tc_attn_grid(64), (16, 1, 1));
        assert_eq!(vit_tc_attn_grid(65), (16, 2, 1));
        assert_eq!(vit_tc_attn_grid(3200), (16, 50, 1));

        assert_eq!(vit_bias_gelu_bf16_grid(256, 4304), (538, 1, 1));
        assert_eq!(vit_bias_gelu_bf16_grid(64, 4608), (144, 1, 1));
    }

    #[test]
    fn sha256_matches_fips_vectors_and_hashes_raw_bytes_before_any_decode() {
        assert_eq!(
            sha256_hex(&hash_image_bytes_sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(&hash_image_bytes_sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(&hash_image_bytes_sha256(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        assert_eq!(
            sha256_hex(&hash_image_bytes_sha256(&vec![b'a'; 1_000_000])),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );

        let junk = b"definitely not a png".to_vec();
        let uri = format!("data:image/png;base64,{}", BASE64_STANDARD.encode(&junk));
        match resolve_image_input(&uri, &VisionUrlPolicy::default()).unwrap() {
            VisionImageInput::Bytes { sha256, bytes } => {
                assert_eq!(bytes, junk);
                assert_eq!(sha256, hash_image_bytes_sha256(&junk));
            }
            other => panic!("expected Bytes, got {other:?}"),
        }
    }

    #[test]
    fn perence_sha256_hash_ref_resolves_without_bytes_and_rejects_malformed_refs() {
        let digest = hash_image_bytes_sha256(b"abc");
        let hex = sha256_hex(&digest);
        let policy = VisionUrlPolicy::default();

        let parsed = resolve_image_input(&format!("perence-sha256:{hex}"), &policy).unwrap();
        assert_eq!(parsed, VisionImageInput::HashRef(digest));
        assert_eq!(parsed.sha256(), digest);
        let upper = resolve_image_input(
            &format!("  perence-sha256:{}  ", hex.to_ascii_uppercase()),
            &policy,
        )
        .unwrap();
        assert_eq!(upper, VisionImageInput::HashRef(digest));

        let short = resolve_image_input("perence-sha256:abcd", &policy).unwrap_err();
        assert!(short.to_string().contains("64 hex"), "{short}");
        let bad =
            resolve_image_input(&format!("perence-sha256:{}zz", &hex[..62]), &policy).unwrap_err();
        assert!(bad.to_string().contains("64 hex"), "{bad}");

        let err = preprocess_image_urls_parallel(&[format!("perence-sha256:{hex}")], 0).unwrap_err();
        assert!(format!("{err:#}").contains("hash-only"), "{err:#}");
    }

    #[test]
    fn https_images_are_gated_by_flag_host_allowlist_and_byte_cap() {
        let off = VisionUrlPolicy::default();
        assert!(!off.allow_https);
        assert_eq!(off.max_https_bytes, 16 * 1024 * 1024);
        assert!(off.https_timeout.as_secs() > 0);
        let err = resolve_image_input("https://cdn.example/ai.webp", &off).unwrap_err();
        assert!(
            err.to_string().contains("unsupported image URL scheme"),
            "{err}"
        );
        assert!(
            err.to_string().contains("QWEN4_ALLOW_HTTPS_IMAGES"),
            "{err}"
        );

        assert!(VisionUrlPolicy::from_env_values(Some("1"), None).allow_https);
        assert!(VisionUrlPolicy::from_env_values(Some("true"), None).allow_https);
        assert!(!VisionUrlPolicy::from_env_values(Some("0"), None).allow_https);
        assert!(!VisionUrlPolicy::from_env_values(None, None).allow_https);

        let on = VisionUrlPolicy::from_env_values(
            Some("1"),
            Some("storage.example, media.example ,"),
        );
        assert_eq!(
            on.allowed_host_suffixes,
            vec![
                "storage.example".to_string(),
                "media.example".to_string()
            ]
        );
        assert!(on.https_host_allowed("https://acct.storage.example/ai.webp?X-Sig=1"));
        assert!(on.https_host_allowed("https://user@media.example:443/a.webp"));
        assert!(!on.https_host_allowed("https://storage.example.evil.com/a.webp"));
        assert!(!on.https_host_allowed("https://notmedia.example/a.webp"));
        let denied = resolve_image_input("https://evil.example/a.webp", &on).unwrap_err();
        assert!(denied.to_string().contains("allowlist"), "{denied}");

        let any = VisionUrlPolicy::from_env_values(Some("1"), None);
        assert!(any.https_host_allowed("https://anything.example/x.png"));
        let http = resolve_image_input("http://anything.example/x.png", &any).unwrap_err();
        assert!(
            http.to_string().contains("unsupported image URL scheme"),
            "{http}"
        );
    }

    #[test]
    fn default_max_pixels_caps_photo_at_1024_tokens() {
        let (h, w) = smart_resize(
            3024,
            4032,
            VIT_SMART_RESIZE_FACTOR,
            VIT_DEFAULT_MIN_PIXELS.min(VIT_DEFAULT_MAX_PIXELS),
            VIT_DEFAULT_MAX_PIXELS,
        );
        let merged = VIT_PATCH_SIZE * VIT_SPATIAL_MERGE_SIZE;
        let vision_tokens = (h as usize / merged) * (w as usize / merged);
        assert!(vision_tokens <= 1024, "{h}x{w} -> {vision_tokens} tokens");
        assert!(w > h, "landscape aspect must survive: {h}x{w}");
    }

    #[test]
    fn image_url_accepts_https_scheme() {
        let policy = VisionUrlPolicy::from_env_values(Some("1"), Some("media.example"));
        let err = resolve_image_input("https://not-allowed.example/photo.webp", &policy)
            .unwrap_err()
            .to_string();
        assert!(!err.contains("unsupported image URL scheme"), "{err}");
        assert!(err.contains("allowlist"), "{err}");
    }

    #[test]
    fn vit_dims_are_32_aligned_and_bf16_embedding_roundtrip_is_compact() {
        assert_eq!(VIT_SMART_RESIZE_FACTOR, 32);
        for (h, w) in [(1080, 1920), (1, 1), (4000, 30), (333, 777), (2048, 2048)] {
            let (rh, rw) = smart_resize(
                h,
                w,
                VIT_SMART_RESIZE_FACTOR,
                VIT_DEFAULT_MIN_PIXELS,
                VIT_DEFAULT_MAX_PIXELS,
            );
            assert!(
                is_vit_aligned(rh, rw),
                "{h}x{w} -> {rh}x{rw} not 32-aligned"
            );
        }
        assert!(!is_vit_aligned(48, 64));
        assert!(!is_vit_aligned(0, 32));

        assert_eq!(f32_to_bf16(1.0), 0x3f80);
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        assert_eq!(f32_to_bf16(f32::from_bits(0x3f80_8000)), 0x3f80);
        assert_eq!(f32_to_bf16(f32::from_bits(0x3f81_8000)), 0x3f82);
        assert_eq!(f32_to_bf16(f32::from_bits(0x3f80_8001)), 0x3f81);
        assert!(bf16_to_f32(f32_to_bf16(f32::NAN)).is_nan());
        assert_eq!(bf16_to_f32(f32_to_bf16(f32::INFINITY)), f32::INFINITY);

        let src: Vec<f32> = (0..4096).map(|i| (i as f32 - 2048.0) * 0.0137).collect();
        let packed = f32_slice_to_bf16(&src);
        assert_eq!(packed.len(), src.len());
        let back = bf16_slice_to_f32(&packed);
        for (a, b) in src.iter().zip(&back) {
            assert!((a - b).abs() <= a.abs() * (1.0 / 256.0), "{a} vs {b}");
        }
    }

    #[test]
    fn vit_fp8_e4m3_quantizer_halves_weight_bytes_and_preserves_accuracy() {
        let bf16_weights: Vec<u16> = (0..1024)
            .map(|i| f32_to_bf16(((i as f32) - 512.0) * 0.0041))
            .collect();
        let (fp8, scale) = quantize_bf16_to_fp8_e4m3_per_tensor(&bf16_weights);
        assert_eq!(fp8.len(), bf16_weights.len(), "FP8 halves BF16 byte footprint (1B vs 2B)");
        assert!(scale > 0.0 && scale.is_finite());

        let mut max_err = 0.0f32;
        for (&raw_bf16, &code) in bf16_weights.iter().zip(&fp8) {
            let orig = bf16_to_f32(raw_bf16);
            let deq = qwen4_weights::fp8_e4m3_to_f32(code) * scale;
            max_err = max_err.max((orig - deq).abs());
        }
        assert!(
            max_err < 0.12,
            "FP8 E4M3 per-tensor reconstruction error too large: {max_err}"
        );

        let (zeros, z_scale) = quantize_bf16_to_fp8_e4m3_per_tensor(&[0u16; 16]);
        assert_eq!(zeros, vec![0u8; 16]);
        assert!(z_scale > 0.0 && z_scale.is_finite());

        assert!(vit_fp8_gemm_shape_supported(3456, 256, 1152));
        assert!(vit_fp8_gemm_shape_supported(2048, 64, 4608));
        assert!(!vit_fp8_gemm_shape_supported(3456, 20, 1152));
        assert!(!vit_fp8_gemm_shape_supported(0, 64, 1152));
    }

    #[test]
    fn gpu_patch_storage_covers_rgb_temporal_channels_and_refuses_overflow() {
        assert_eq!(device_patch_bytes(4, 4), Some(16 * 16 * 16 * 6 * 4));
        assert_eq!(device_patch_bytes(0, 2), None);
        assert_eq!(device_patch_bytes(usize::MAX, 2), None);
        assert_eq!(device_patch_bytes(usize::MAX / 2, 1), None);
    }

    #[test]
    fn pro6000_lever5_nvjpeg_and_gpu_resize_norm_patchify_parity() {
        assert!(is_jpeg_bytes(&[0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10]));
        assert!(!is_jpeg_bytes(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A]));
        assert!(!is_jpeg_bytes(&[]));
        assert!(!is_jpeg_bytes(&[0xFF, 0xD8]));

        let mut img256 = image::RgbImage::new(256, 256);
        for y in 0..256u32 {
            for x in 0..256u32 {
                img256.put_pixel(
                    x,
                    y,
                    image::Rgb([x as u8, y as u8, ((x + y) / 2) as u8]),
                );
            }
        }
        let mut png256 = std::io::Cursor::new(Vec::new());
        img256
            .write_to(&mut png256, image::ImageFormat::Png)
            .expect("encode 256x256 png");
        let cpu256 = preprocess_image_bytes(png256.get_ref(), VIT_DEFAULT_MAX_PIXELS)
            .expect("cpu preprocess 256x256");
        let gpu_ref256 =
            gpu_resize_norm_patchify_rgb_ref(img256.as_raw(), 256, 256, VIT_DEFAULT_MAX_PIXELS)
                .expect("gpu ref 256x256");
        assert_eq!(gpu_ref256.grid_thw, (1, 16, 16));
        assert_eq!(gpu_ref256.grid_thw, cpu256.grid_thw);
        assert_eq!(gpu_ref256.num_patches, cpu256.num_patches);
        assert_eq!(gpu_ref256.num_merged_tokens, cpu256.num_merged_tokens);
        assert_eq!(gpu_ref256.patches_f32.len(), cpu256.patches_f32.len());
        let max_err256 = gpu_ref256
            .patches_f32
            .iter()
            .zip(&cpu256.patches_f32)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err256 <= 1e-6,
            "256x256 identity patchify max_err={max_err256}"
        );

        let mut img64 = image::RgbImage::new(64, 64);
        for y in 0..64u32 {
            for x in 0..64u32 {
                img64.put_pixel(
                    x,
                    y,
                    image::Rgb([
                        ((x * 4) & 0xFF) as u8,
                        ((y * 4) & 0xFF) as u8,
                        (((x + y) * 2) & 0xFF) as u8,
                    ]),
                );
            }
        }
        let mut png64 = std::io::Cursor::new(Vec::new());
        img64
            .write_to(&mut png64, image::ImageFormat::Png)
            .expect("encode 64x64 png");
        let cpu64 = preprocess_image_bytes(png64.get_ref(), VIT_DEFAULT_MAX_PIXELS)
            .expect("cpu preprocess 64x64");
        let gpu_ref64 =
            gpu_resize_norm_patchify_rgb_ref(img64.as_raw(), 64, 64, VIT_DEFAULT_MAX_PIXELS)
                .expect("gpu ref 64x64");
        assert_eq!(gpu_ref64.grid_thw, cpu64.grid_thw);
        let max_err64 = gpu_ref64
            .patches_f32
            .iter()
            .zip(&cpu64.patches_f32)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err64 < 0.01,
            "64x64->256x256 upscale patchify max_err={max_err64}"
        );

        let max_1080p = 1920u64 * 1088u64;
        let mut img_hd = image::RgbImage::new(1920, 1080);
        for y in 0..1080u32 {
            for x in 0..1920u32 {
                img_hd.put_pixel(
                    x,
                    y,
                    image::Rgb([
                        ((x * 255) / 1919) as u8,
                        ((y * 255) / 1079) as u8,
                        (((x + y) * 255) / (1919 + 1079)) as u8,
                    ]),
                );
            }
        }
        let mut png_hd = std::io::Cursor::new(Vec::new());
        img_hd
            .write_to(&mut png_hd, image::ImageFormat::Png)
            .expect("encode 1080p png");
        let cpu_hd = preprocess_image_bytes(png_hd.get_ref(), max_1080p)
            .expect("cpu preprocess 1080p");
        let gpu_ref_hd = gpu_resize_norm_patchify_rgb_ref(img_hd.as_raw(), 1080, 1920, max_1080p)
            .expect("gpu ref 1080p");
        assert_eq!(gpu_ref_hd.grid_thw, (1, 68, 120));
        assert_eq!(gpu_ref_hd.num_patches, 8_160);
        assert_eq!(gpu_ref_hd.num_merged_tokens, 2_040);
        assert_eq!(gpu_ref_hd.grid_thw, cpu_hd.grid_thw);
        let max_err_hd = gpu_ref_hd
            .patches_f32
            .iter()
            .zip(&cpu_hd.patches_f32)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err_hd < 0.025,
            "1080p GPU Catmull-Rom resize+norm+patchify diverged from CPU: max_err={max_err_hd}"
        );
    }
}
