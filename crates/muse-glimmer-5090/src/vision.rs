use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;

use anyhow::{Context, Result, bail};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use image::imageops::FilterType;

use crate::blind_cache::smart_resize_muse_vision;
use crate::model_config::{
    VISION_MAX_IMAGE_TOKENS, VISION_MAX_VIDEO_FRAME_TOKENS, VISION_MERGE_SIZE, VISION_PATCH_SIZE,
    VISION_PATCH_TEMPORAL,
};
use crate::tokenizer::fast_hash_bytes_runtime;

#[derive(Debug, Clone)]
pub struct PreprocessedMedia {
    pub grid_thw: [u32; 3],
    pub patches_f32: Vec<f32>,
    pub merged_tokens: usize,
    pub content_hash: u64,
}

#[derive(Debug, Clone)]
pub struct VisionPrepPlan {
    pub window_index: Vec<i32>,
    pub reverse_index: Vec<i32>,
    pub cu_seqlens: Vec<i32>,
    pub cu_window_seqlens: Vec<i32>,
    pub pos_hw: Vec<i32>,
    pub pixel_shuffle_index: Vec<i32>,
    pub interp_indices: Vec<i32>,
    pub interp_weights: Vec<f32>,
}

fn axis_bilinear_align_false_zeros(coord: f32, src_len: usize, in_size: usize) -> ([i32; 2], [f32; 2]) {
    let scale = src_len as f32 / in_size as f32;
    let src_pos = (coord + 0.5) * scale - 0.5;
    let lo = src_pos.floor() as i32;
    let hi = lo + 1;
    let t = src_pos - lo as f32;
    let w0 = 1.0 - t;
    let w1 = t;
    let i0 = if lo >= 0 && lo < src_len as i32 { lo } else { -1 };
    let i1 = if hi >= 0 && hi < src_len as i32 { hi } else { -1 };
    ([i0, i1], [if i0 >= 0 { w0 } else { 0.0 }, if i1 >= 0 { w1 } else { 0.0 }])
}

pub fn build_vision_prep_plan(grids: &[[u32; 3]]) -> VisionPrepPlan {
    let vit_win = 32usize;
    let pos_side = 32usize;
    let merge = VISION_MERGE_SIZE;
    let mut window_index = Vec::new();
    let mut cu_seqlens = vec![0i32];
    let mut cu_window_seqlens = vec![0i32];
    let mut pos_hw = Vec::new();
    let mut pixel_shuffle_index = Vec::new();
    let mut interp_indices = Vec::new();
    let mut interp_weights = Vec::new();

    let mut offset = 0usize;
    for &[gt, gh, gw] in grids {
        let (t, h, w) = (gt as usize, gh as usize, gw as usize);
        let n_img = t * h * w;
        cu_seqlens.push((offset + n_img) as i32);

        let pad_h = (vit_win - (h % vit_win)) % vit_win;
        let pad_w = (vit_win - (w % vit_win)) % vit_win;
        let nw_h = (h + pad_h) / vit_win;
        let nw_w = (w + pad_w) / vit_win;
        let mut cur_win_end = *cu_window_seqlens.last().unwrap_or(&0);
        for ft in 0..t {
            for wh in 0..nw_h {
                for ww in 0..nw_w {
                    let mut cnt = 0i32;
                    for ih in 0..vit_win {
                        let r = wh * vit_win + ih;
                        if r >= h {
                            continue;
                        }
                        for iw in 0..vit_win {
                            let c = ww * vit_win + iw;
                            if c >= w {
                                continue;
                            }
                            let idx = offset + ft * h * w + r * w + c;
                            window_index.push(idx as i32);
                            cnt += 1;
                        }
                    }
                    if cnt > 0 {
                        cur_win_end += cnt;
                        cu_window_seqlens.push(cur_win_end);
                    }
                }
            }
        }

        for ft in 0..t {
            let f_off = offset + ft * h * w;
            for bh in 0..(h / merge) {
                for bw in 0..(w / merge) {
                    for ih in 0..merge {
                        for iw in 0..merge {
                            let r = bh * merge + ih;
                            let c = bw * merge + iw;
                            pixel_shuffle_index.push((f_off + r * w + c) as i32);
                        }
                    }
                }
            }
        }

        for _ in 0..t {
            for r in 0..h {
                for c in 0..w {
                    pos_hw.push(c as i32 + 1);
                    pos_hw.push(r as i32 + 1);
                    let (ht, hw) = axis_bilinear_align_false_zeros(c as f32, pos_side, w);
                    let (wt, ww) = axis_bilinear_align_false_zeros(r as f32, pos_side, h);
                    for a in 0..2 {
                        for b in 0..2 {
                            if ht[a] >= 0 && wt[b] >= 0 {
                                interp_indices.push(ht[a] * pos_side as i32 + wt[b]);
                                interp_weights.push(hw[a] * ww[b]);
                            } else {
                                interp_indices.push(0);
                                interp_weights.push(0.0);
                            }
                        }
                    }
                }
            }
        }

        offset += n_img;
    }

    let mut reverse_index = vec![0i32; window_index.len()];
    for (new_pos, &orig_pos) in window_index.iter().enumerate() {
        reverse_index[orig_pos as usize] = new_pos as i32;
    }

    let mut reordered_pos = vec![0i32; pos_hw.len()];
    for (new_pos, &orig_pos) in window_index.iter().enumerate() {
        let op = orig_pos as usize;
        reordered_pos[new_pos * 2] = pos_hw[op * 2];
        reordered_pos[new_pos * 2 + 1] = pos_hw[op * 2 + 1];
    }

    VisionPrepPlan {
        window_index,
        reverse_index,
        cu_seqlens,
        cu_window_seqlens,
        pos_hw: reordered_pos,
        pixel_shuffle_index,
        interp_indices,
        interp_weights,
    }
}

pub fn patchify_rgb_frame_pair(
    frame0: &[u8],
    frame1: &[u8],
    width: usize,
    height: usize,
    patch_size: usize,
) -> Vec<f32> {
    let gh = height / patch_size;
    let gw = width / patch_size;
    let p2 = patch_size * patch_size;
    let patch_dim = VISION_PATCH_TEMPORAL * 3 * p2;
    let mut out = vec![0.0f32; gh * gw * patch_dim];
    let scale = 1.0f32 / 255.0f32;
    for pr in 0..gh {
        for pc in 0..gw {
            let base = (pr * gw + pc) * patch_dim;
            for c in 0..3usize {
                for py in 0..patch_size {
                    let y = pr * patch_size + py;
                    for px in 0..patch_size {
                        let x = pc * patch_size + px;
                        let pix = (y * width + x) * 3 + c;
                        let v0 = (frame0[pix] as f32 * scale - 0.5) / 0.5;
                        let v1 = (frame1[pix] as f32 * scale - 0.5) / 0.5;
                        let sp = py * patch_size + px;
                        out[base + c * p2 + sp] = v0;
                        out[base + 3 * p2 + c * p2 + sp] = v1;
                    }
                }
            }
        }
    }
    out
}

pub fn decode_and_preprocess_image_bytes(raw: &[u8], max_tokens: u32) -> Result<PreprocessedMedia> {
    let hash = fast_hash_bytes_runtime(raw) ^ ((max_tokens as u64).rotate_left(17));
    let img = image::load_from_memory(raw).context("decode image bytes")?;
    let (tw, th) = (img.width(), img.height());
    let (rh, rw) = smart_resize_muse_vision(
        th,
        tw,
        VISION_PATCH_SIZE as u32,
        VISION_MERGE_SIZE as u32,
        max_tokens.min(VISION_MAX_IMAGE_TOKENS as u32),
    );
    let resized = if rh != th || rw != tw {
        img.resize_exact(rw, rh, FilterType::Lanczos3)
    } else {
        img
    };
    let rgb = resized.to_rgb8();
    let bytes = rgb.as_raw();
    let patches_f32 = patchify_rgb_frame_pair(bytes, bytes, rw as usize, rh as usize, VISION_PATCH_SIZE);
    let gh = rh / VISION_PATCH_SIZE as u32;
    let gw = rw / VISION_PATCH_SIZE as u32;
    let merged_tokens = ((gh * gw) / (VISION_MERGE_SIZE * VISION_MERGE_SIZE) as u32) as usize;
    Ok(PreprocessedMedia {
        grid_thw: [1, gh, gw],
        patches_f32,
        merged_tokens,
        content_hash: hash,
    })
}

pub fn decode_image_data_url(url: &str, max_tokens: u32) -> Result<PreprocessedMedia> {
    let trimmed = url.trim();
    if let Some(rest) = trimmed.strip_prefix("data:") {
        let Some((_, b64)) = rest.split_once("base64,") else {
            bail!("unsupported image data URL (expected base64)");
        };
        let raw = STANDARD.decode(b64.trim()).context("decode base64 image")?;
        return decode_and_preprocess_image_bytes(&raw, max_tokens);
    }
    bail!("remote image URLs disabled; pass data:image/...;base64,...")
}

pub fn preprocess_video_frame_urls(urls: &[String]) -> Result<PreprocessedMedia> {
    if urls.is_empty() {
        bail!("empty video frame list");
    }
    let mut frames_raw = Vec::with_capacity(urls.len());
    let mut h = 0u64;
    for u in urls {
        let trimmed = u.trim();
        let Some(rest) = trimmed.strip_prefix("data:") else {
            bail!("unsupported video frame URL");
        };
        let Some((_, b64)) = rest.split_once("base64,") else {
            bail!("expected base64 video frame");
        };
        let raw = STANDARD.decode(b64.trim()).context("decode video frame")?;
        h ^= fast_hash_bytes_runtime(&raw).rotate_left(7);
        frames_raw.push(image::load_from_memory(&raw).context("decode frame image")?);
    }
    if frames_raw.len() % 2 == 1 {
        let last = frames_raw.last().unwrap().clone();
        frames_raw.push(last);
    }
    let first = &frames_raw[0];
    let (rh, rw) = smart_resize_muse_vision(
        first.height(),
        first.width(),
        VISION_PATCH_SIZE as u32,
        VISION_MERGE_SIZE as u32,
        VISION_MAX_VIDEO_FRAME_TOKENS as u32,
    );
    let gh = rh / VISION_PATCH_SIZE as u32;
    let gw = rw / VISION_PATCH_SIZE as u32;
    let gt = (frames_raw.len() / 2) as u32;
    let mut patches_f32 = Vec::with_capacity(gt as usize * (gh * gw) as usize * VISION_PATCH_TEMPORAL * 3 * VISION_PATCH_SIZE * VISION_PATCH_SIZE);
    for pair in frames_raw.chunks_exact(2) {
        let r0 = pair[0].resize_exact(rw, rh, FilterType::Triangle).to_rgb8();
        let r1 = pair[1].resize_exact(rw, rh, FilterType::Triangle).to_rgb8();
        patches_f32.extend_from_slice(&patchify_rgb_frame_pair(
            r0.as_raw(),
            r1.as_raw(),
            rw as usize,
            rh as usize,
            VISION_PATCH_SIZE,
        ));
    }
    let merged_tokens = ((gt * gh * gw) / (VISION_MERGE_SIZE * VISION_MERGE_SIZE) as u32) as usize;
    Ok(PreprocessedMedia {
        grid_thw: [gt, gh, gw],
        patches_f32,
        merged_tokens,
        content_hash: h ^ ((gt as u64) << 40),
    })
}

pub struct VisionEmbedCache {
    max_bytes: usize,
    used_bytes: usize,
    order: VecDeque<u64>,
    map: HashMap<u64, (usize, Vec<u16>)>,
}

impl VisionEmbedCache {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            used_bytes: 0,
            order: VecDeque::new(),
            map: HashMap::new(),
        }
    }

    pub fn global() -> &'static Mutex<Self> {
        static CACHE: std::sync::OnceLock<Mutex<VisionEmbedCache>> = std::sync::OnceLock::new();
        CACHE.get_or_init(|| Mutex::new(Self::new(256 * 1024 * 1024)))
    }

    pub fn get(&self, hash: u64) -> Option<(usize, Vec<u16>)> {
        self.map.get(&hash).cloned()
    }

    pub fn insert(&mut self, hash: u64, n_tokens: usize, embeds_bf16: Vec<u16>) {
        let bytes = embeds_bf16.len() * 2;
        if bytes > self.max_bytes {
            return;
        }
        if let Some((_, old)) = self.map.remove(&hash) {
            self.used_bytes = self.used_bytes.saturating_sub(old.len() * 2);
            self.order.retain(|x| *x != hash);
        }
        while self.used_bytes.saturating_add(bytes) > self.max_bytes {
            let Some(ev) = self.order.pop_front() else {
                break;
            };
            if let Some((_, old)) = self.map.remove(&ev) {
                self.used_bytes = self.used_bytes.saturating_sub(old.len() * 2);
            }
        }
        self.used_bytes += bytes;
        self.order.push_back(hash);
        self.map.insert(hash, (n_tokens, embeds_bf16));
    }
}
