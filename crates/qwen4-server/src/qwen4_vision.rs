//! Exact Qwen3-VL / Qwen4 Vision preprocessing (smart resize, merge-block patchification,
//! bilinear position embedding interpolation, 2D RoPE) and (`#[cfg(feature = "cuda")]`) the
//! 27-block Blackwell GPU ViT encoder.

use std::path::Path;

use anyhow::{Context, bail};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use image::imageops::FilterType;

/// Exact Qwen4 `vision_config` architectural constants (`Qwen3VLMoeVisionModel`).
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

/// Flattened input patch dimension: `3 * 2 * 16 * 16 = 1536`.
pub const VIT_PATCH_DIM: usize =
    VIT_IN_CHANNELS * VIT_TEMPORAL_PATCH_SIZE * VIT_PATCH_SIZE * VIT_PATCH_SIZE;
/// 2D RoPE half-head dimension: `head_dim / 2 = 36` (`[18_h, 18_w]`).
pub const VIT_ROPE_HALF_DIM: usize = VIT_HEAD_DIM / 2;
/// 2D RoPE per-axis frequency count: `head_dim / 4 = 18`.
pub const VIT_ROPE_AXIS_DIM: usize = VIT_HEAD_DIM / 4;
/// 2D RoPE base frequency (`VisionRotaryEmbedding`).
pub const VIT_ROPE_THETA: f64 = 10_000.0;
/// Smart-resize pixel alignment factor: `patch_size * spatial_merge_size = 32`.
pub const VIT_SMART_RESIZE_FACTOR: u32 = (VIT_PATCH_SIZE * VIT_SPATIAL_MERGE_SIZE) as u32;
/// Default minimum total pixels (`256 * 256 = 65_536`).
pub const VIT_DEFAULT_MIN_PIXELS: u64 = 65_536;
/// Default maximum total pixels (`1024 * 1024 = 1_048_576`, `<= 4096` patches / `1024` LLM tokens).
pub const VIT_DEFAULT_MAX_PIXELS: u64 = 1_048_576;

/// CPU-preprocessed image ready for Qwen3-VL / Qwen4 ViT encoding.
#[derive(Debug, Clone)]
pub struct PreprocessedImage {
    /// Grid `(t=1, grid_h, grid_w)` where `grid_h` and `grid_w` are even multiples of `spatial_merge_size = 2`.
    pub grid_thw: (usize, usize, usize),
    /// Number of patches `t * grid_h * grid_w`.
    pub num_patches: usize,
    /// Number of merged LLM visual tokens `t * (grid_h / 2) * (grid_w / 2)`.
    pub num_merged_tokens: usize,
    /// Flattened patches in exact Qwen3-VL `(bh, bw, mh, mw)` merge-block order:
    /// shape `[num_patches, 1536]` where each patch is `[c=3, tp=2, ph=16, pw=16]` normalized `(px/255.0 - 0.5) / 0.5`.
    pub patches_f32: Vec<f32>,
    /// 2D RoPE cosine table `[num_patches, 36]` (`[cos_h(18), cos_w(18)]`, `theta = 10000.0`).
    pub rope_cos: Vec<f32>,
    /// 2D RoPE sine table `[num_patches, 36]` (`[sin_h(18), sin_w(18)]`, `theta = 10000.0`).
    pub rope_sin: Vec<f32>,
}

/// Exact `Qwen2VLImageProcessorFast` smart resize:
/// Rounds `(height, width)` to multiples of `factor` (typically `32 = patch_size * merge_size`),
/// clamping total pixels to `[min_pixels, max_pixels]` while preserving aspect ratio.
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

/// Decodes raw image bytes (PNG/JPEG/WebP/GIF via `image` crate) and builds [`PreprocessedImage`].
pub fn preprocess_image_bytes(bytes: &[u8], max_pixels: u64) -> anyhow::Result<PreprocessedImage> {
    if bytes.is_empty() {
        bail!("image byte payload is empty");
    }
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

    // Normalize with mean=0.5, std=0.5: (px / 255.0 - 0.5) / 0.5.
    // Single-image frame is tiled across temporal_patch_size = 2 identical frames.
    // Patch order: (bh, bw, mh, mw); per-patch layout: [c=3, tp=2, ph=16, pw=16].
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
                        // Duplicate identical frame for tp = 1..VIT_TEMPORAL_PATCH_SIZE.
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
        grid_thw,
        num_patches,
        num_merged_tokens,
        patches_f32,
        rope_cos,
        rope_sin,
    })
}

/// Decodes an OpenAI `image_url` string:
/// - `data:image/...;base64,<b64>` -> base64 decode
/// - `file://<path>` or existing local path -> `std::fs::read`
/// - Rejects unsupported schemes cleanly with a helpful error.
pub fn load_image_from_url(url: &str) -> anyhow::Result<Vec<u8>> {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        bail!("image_url is empty");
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
        let cleaned: String = payload
            .chars()
            .filter(|c| !c.is_ascii_whitespace())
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
        return std::fs::read(path_str)
            .with_context(|| format!("failed to read local image at `{path_str}`"));
    }

    if let Some((scheme, _)) = trimmed.split_once("://")
        && !scheme.is_empty()
        && scheme
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
    {
        bail!(
            "unsupported image URL scheme `{scheme}://`; provide a `data:image/...;base64,...` URI or a local `file://` path"
        );
    }

    let path = Path::new(trimmed);
    if path.is_file() {
        return std::fs::read(path)
            .with_context(|| format!("failed to read local image at `{}`", path.display()));
    }

    bail!(
        "image path `{trimmed}` does not exist; provide a `data:image/...;base64,...` URI or an existing local file path"
    )
}

/// Computes exact Qwen3-VL `fast_pos_embed_interpolate_from_list` bilinear interpolation from
/// `pos_embed_bf16_u16` (`[2304, 1152]` BF16 raw values as `u16` little-endian) for `(t, h, w)`,
/// returning `[t * h * w, 1152]` F32 in `(bh, bw, mh, mw)` merge-block order.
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

/// Computes 2D RoPE `(cos, sin)` tables of length `t * h * w * 36` (`[cos_h(18), cos_w(18)]`,
/// `theta = 10000.0`) in `(bh, bw, mh, mw)` merge-block order (matching `RotaryPosMixin::rot_pos_ids`).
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
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[cfg(feature = "cuda")]
pub use cuda_vit::VisionEncoderGpu;

#[cfg(feature = "cuda")]
mod cuda_vit {
    use std::collections::{BTreeMap, BTreeSet};
    use std::ffi::{CString, c_char, c_int, c_void};
    use std::fs::File;
    use std::io::{Read, Seek, SeekFrom};
    use std::path::{Path, PathBuf};
    use std::ptr;
    use std::sync::Arc;

    use anyhow::{Context, bail};
    use qwen4_kernels::{CudaBackend, CudaFunction, DeviceBuffer, PtxModule};
    use serde::Deserialize;

    use super::{
        PreprocessedImage, VIT_DEPTH, VIT_HIDDEN_SIZE, VIT_INTERMEDIATE_SIZE, VIT_NUM_HEADS,
        VIT_NUM_POS_EMBED, VIT_OUT_HIDDEN_SIZE, VIT_PATCH_DIM, VIT_ROPE_HALF_DIM,
        VIT_SPATIAL_MERGE_SIZE, interpolate_pos_embed,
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

    struct CublasVisionGemm {
        lib: *mut c_void,
        handle: *mut c_void,
        set_stream: CublasSetStreamFn,
        gemm_ex: CublasGemmExFn,
        destroy: CublasDestroyFn,
    }

    // SAFETY: cuBLAS handle is synchronized via CUDA streams and used under serialized calls.
    unsafe impl Send for CublasVisionGemm {}
    unsafe impl Sync for CublasVisionGemm {}

    impl CublasVisionGemm {
        fn new(stream: *mut c_void) -> anyhow::Result<Self> {
            unsafe extern "C" {
                fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
                fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
                fn dlclose(handle: *mut c_void) -> c_int;
            }
            const RTLD_NOW: c_int = 2;
            let mut lib = ptr::null_mut();
            for cand in ["libcublas.so.13", "libcublas.so.12", "libcublas.so"] {
                let c = CString::new(cand).context("invalid library name")?;
                // SAFETY: `c` is a valid NUL-terminated library soname.
                lib = unsafe { dlopen(c.as_ptr(), RTLD_NOW) };
                if !lib.is_null() {
                    break;
                }
            }
            if lib.is_null() {
                bail!("failed to load libcublas (tried libcublas.so.13, libcublas.so.12, libcublas.so)");
            }

            let load_sym = |name: &str| -> anyhow::Result<*mut c_void> {
                let c = CString::new(name).context("invalid symbol name")?;
                // SAFETY: `lib` is a valid dlopen handle and `c` is NUL-terminated.
                let p = unsafe { dlsym(lib, c.as_ptr()) };
                if p.is_null() {
                    bail!("missing cuBLAS symbol `{name}`");
                }
                Ok(p)
            };

            let init_res: anyhow::Result<Self> = (|| {
                let p_create = load_sym("cublasCreate_v2")?;
                let p_set_stream = load_sym("cublasSetStream_v2")?;
                let p_gemm_ex = load_sym("cublasGemmEx")?;
                let p_destroy = load_sym("cublasDestroy_v2")?;

                // SAFETY: Symbol pointers match standard cuBLAS C ABI signatures.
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
                        set_stream,
                        gemm_ex,
                        destroy,
                    })
                }
            })();

            if init_res.is_err() {
                // SAFETY: `lib` was successfully opened by `dlopen` above.
                unsafe {
                    let _ = dlclose(lib);
                }
            }
            init_res
        }

        fn bind_stream(&self, stream: *mut c_void) -> anyhow::Result<()> {
            // SAFETY: `self.handle` is a valid cuBLAS handle and `stream` is a valid CUstream.
            let status = unsafe { (self.set_stream)(self.handle, stream) };
            if status != 0 {
                bail!("cublasSetStream_v2 failed with status {status}");
            }
            Ok(())
        }

        /// Computes row-major `Y[m, n_out] (F32) = X[m, k] (BF16) @ W[n_out, k]^T (BF16)`.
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
            // SAFETY: Device pointers and leading dimensions match row-major
            // `Y[m, n_out] = X[m, k] @ W[n_out, k]^T` viewed in column-major order.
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
    }

    impl Drop for CublasVisionGemm {
        fn drop(&mut self) {
            unsafe extern "C" {
                fn dlclose(handle: *mut c_void) -> c_int;
            }
            // SAFETY: `handle` and `lib` were created in `CublasVisionGemm::new`.
            unsafe {
                if !self.handle.is_null() {
                    let _ = (self.destroy)(self.handle);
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

    struct VitBlockWeights {
        norm1_w: DeviceBuffer,
        norm1_b: DeviceBuffer,
        norm2_w: DeviceBuffer,
        norm2_b: DeviceBuffer,
        qkv_w: DeviceBuffer,
        qkv_b: DeviceBuffer,
        proj_w: DeviceBuffer,
        proj_b: DeviceBuffer,
        fc1_w: DeviceBuffer,
        fc1_b: DeviceBuffer,
        fc2_w: DeviceBuffer,
        fc2_b: DeviceBuffer,
    }

    struct VitMergerWeights {
        norm_w: DeviceBuffer,
        norm_b: DeviceBuffer,
        fc1_w: DeviceBuffer,
        fc1_b: DeviceBuffer,
        fc2_w: DeviceBuffer,
        fc2_b: DeviceBuffer,
    }

    struct VitKernels {
        _module: PtxModule,
        f32_to_bf16_vec: CudaFunction,
        vit_layernorm_f32: CudaFunction,
        vit_add_bias_gelu_tanh_f32: CudaFunction,
        vit_add_bias_gelu_exact_f32: CudaFunction,
        vit_add_bias_residual_f32: CudaFunction,
        vit_2d_rope_attn_f32: CudaFunction,
    }

    /// Live 27-block Qwen3-VL / Qwen4 Blackwell GPU Vision Encoder (`sm_121`).
    pub struct VisionEncoderGpu {
        pos_embed_u16: Vec<u16>,
        patch_embed_w: DeviceBuffer,
        patch_embed_b: DeviceBuffer,
        blocks: Vec<VitBlockWeights>,
        merger: VitMergerWeights,
        kernels: VitKernels,
        cublas: CublasVisionGemm,
    }

    impl VisionEncoderGpu {
        /// Loads all 333 `model.visual.*` BF16 tensors from `checkpoint_dir` and the 6 ViT CUDA
        /// kernels from `cubin_path`.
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
            let mut pos_embed_u16 = Vec::with_capacity(VIT_NUM_POS_EMBED * VIT_HIDDEN_SIZE);
            for chunk in pos_bytes.chunks_exact(2) {
                pos_embed_u16.push(u16::from_le_bytes([chunk[0], chunk[1]]));
            }

            let mut upload = |suffix: &str, elems: usize| -> anyhow::Result<DeviceBuffer> {
                let bytes = read_bf16_bytes(suffix, elems)?;
                let mut dev = backend.alloc_device_bytes_raw(bytes.len())?;
                dev.copy_from_host(&bytes)?;
                Ok(dev)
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

            let cubin_bytes = std::fs::read(cubin_path)
                .with_context(|| format!("failed to read cubin at {}", cubin_path.display()))?;
            let module = backend.load_cubin_module(&cubin_bytes)?;
            let kernels = VitKernels {
                f32_to_bf16_vec: module.get_function("f32_to_bf16_vec")?,
                vit_layernorm_f32: module.get_function("vit_layernorm_f32")?,
                vit_add_bias_gelu_tanh_f32: module.get_function("vit_add_bias_gelu_tanh_f32")?,
                vit_add_bias_gelu_exact_f32: module.get_function("vit_add_bias_gelu_exact_f32")?,
                vit_add_bias_residual_f32: module.get_function("vit_add_bias_residual_f32")?,
                vit_2d_rope_attn_f32: module.get_function("vit_2d_rope_attn_f32")?,
                _module: module,
            };

            let cublas = CublasVisionGemm::new(backend.raw_stream())?;

            Ok(Self {
                pos_embed_u16,
                patch_embed_w,
                patch_embed_b,
                blocks,
                merger,
                kernels,
                cublas,
            })
        }

        /// Encodes `images` through the 27-block ViT + 2x2 spatial merger and returns the
        /// concatenated `[total_merged_tokens, 2048]` F32 visual embeddings on the GPU.
        pub fn encode_images_to_device(
            &self,
            backend: &CudaBackend,
            images: &[PreprocessedImage],
        ) -> anyhow::Result<(DeviceBuffer, usize)> {
            backend.make_current()?;
            if images.is_empty() {
                return Ok((backend.alloc_device_bytes_raw(0)?, 0));
            }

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

            let mut all_patches = Vec::with_capacity(total_patches * VIT_PATCH_DIM);
            let mut all_pos_embed = Vec::with_capacity(total_patches * VIT_HIDDEN_SIZE);
            let mut all_cos = Vec::with_capacity(total_patches * VIT_ROPE_HALF_DIM);
            let mut all_sin = Vec::with_capacity(total_patches * VIT_ROPE_HALF_DIM);
            for img in images {
                all_patches.extend_from_slice(&img.patches_f32);
                all_pos_embed.extend_from_slice(&interpolate_pos_embed(
                    &self.pos_embed_u16,
                    img.grid_thw,
                ));
                all_cos.extend_from_slice(&img.rope_cos);
                all_sin.extend_from_slice(&img.rope_sin);
            }

            let stream = backend.raw_stream();
            self.cublas.bind_stream(stream)?;

            let mut d_patches = upload_f32(backend, &all_patches)?;
            let mut d_norm = upload_f32(backend, &all_pos_embed)?;
            let d_cos = upload_f32(backend, &all_cos)?;
            let d_sin = upload_f32(backend, &all_sin)?;
            let d_cu_seqlens = upload_i32(backend, &cu_seqlens)?;

            // Shared scratch allocations reused across all 27 blocks + merger.
            let bf16_elems = (total_patches * VIT_INTERMEDIATE_SIZE)
                .max(total_patches * VIT_PATCH_DIM)
                .max(total_merged * VIT_MERGER_HIDDEN_SIZE);
            let d_bf16 = backend.alloc_device_bytes_raw(bf16_elems * 2)?;
            let d_x = backend.alloc_device_bytes_raw(total_patches * VIT_HIDDEN_SIZE * 4)?;
            let qkv_or_mlp_elems = (total_patches * VIT_INTERMEDIATE_SIZE)
                .max(total_patches * VIT_QKV_DIM)
                .max(total_merged * VIT_MERGER_HIDDEN_SIZE);
            let d_qkv_or_mlp = backend.alloc_device_bytes_raw(qkv_or_mlp_elems * 4)?;
            let d_attn_or_proj =
                backend.alloc_device_bytes_raw(total_patches * VIT_HIDDEN_SIZE * 4)?;
            let d_out = backend.alloc_device_bytes_raw(total_merged * VIT_OUT_HIDDEN_SIZE * 4)?;

            let n_i32 = total_patches as i32;
            let num_segs_i32 = (cu_seqlens.len() - 1) as i32;

            // 1. Patch embedding: x = patches @ patch_embed.w^T + patch_embed.b + pos_embed.
            self.launch_f32_to_bf16(
                stream,
                d_patches.device_ptr(),
                d_bf16.device_ptr(),
                total_patches * VIT_PATCH_DIM,
            )?;
            self.cublas.gemm_bf16_f32(
                self.patch_embed_w.device_ptr(),
                d_bf16.device_ptr(),
                d_x.device_ptr(),
                (VIT_HIDDEN_SIZE as i32, n_i32, VIT_PATCH_DIM as i32),
            )?;
            self.launch_add_bias_residual(
                stream,
                d_x.device_ptr(),
                self.patch_embed_b.device_ptr(),
                d_norm.device_ptr(),
                d_x.device_ptr(),
                (n_i32, VIT_HIDDEN_SIZE as i32),
            )?;
            // `d_patches` is no longer needed; keep `_keep` scoped cleanly.
            let _ = &mut d_patches;

            // 2. 27 ViT Transformer blocks.
            for blk in &self.blocks {
                // Attention sub-block.
                self.launch_layernorm(
                    stream,
                    d_x.device_ptr(),
                    blk.norm1_w.device_ptr(),
                    blk.norm1_b.device_ptr(),
                    d_norm.device_ptr(),
                    (n_i32, VIT_HIDDEN_SIZE as i32),
                )?;
                self.launch_f32_to_bf16(
                    stream,
                    d_norm.device_ptr(),
                    d_bf16.device_ptr(),
                    total_patches * VIT_HIDDEN_SIZE,
                )?;
                self.cublas.gemm_bf16_f32(
                    blk.qkv_w.device_ptr(),
                    d_bf16.device_ptr(),
                    d_qkv_or_mlp.device_ptr(),
                    (VIT_QKV_DIM as i32, n_i32, VIT_HIDDEN_SIZE as i32),
                )?;
                self.launch_add_bias_residual(
                    stream,
                    d_qkv_or_mlp.device_ptr(),
                    blk.qkv_b.device_ptr(),
                    0,
                    d_qkv_or_mlp.device_ptr(),
                    (n_i32, VIT_QKV_DIM as i32),
                )?;
                self.launch_2d_rope_attn(
                    stream,
                    d_qkv_or_mlp.device_ptr(),
                    (d_cos.device_ptr(), d_sin.device_ptr()),
                    d_cu_seqlens.device_ptr(),
                    d_attn_or_proj.device_ptr(),
                    (num_segs_i32, n_i32),
                )?;
                self.launch_f32_to_bf16(
                    stream,
                    d_attn_or_proj.device_ptr(),
                    d_bf16.device_ptr(),
                    total_patches * VIT_HIDDEN_SIZE,
                )?;
                self.cublas.gemm_bf16_f32(
                    blk.proj_w.device_ptr(),
                    d_bf16.device_ptr(),
                    d_attn_or_proj.device_ptr(),
                    (VIT_HIDDEN_SIZE as i32, n_i32, VIT_HIDDEN_SIZE as i32),
                )?;
                self.launch_add_bias_residual(
                    stream,
                    d_attn_or_proj.device_ptr(),
                    blk.proj_b.device_ptr(),
                    d_x.device_ptr(),
                    d_x.device_ptr(),
                    (n_i32, VIT_HIDDEN_SIZE as i32),
                )?;

                // MLP sub-block (gelu_pytorch_tanh).
                self.launch_layernorm(
                    stream,
                    d_x.device_ptr(),
                    blk.norm2_w.device_ptr(),
                    blk.norm2_b.device_ptr(),
                    d_norm.device_ptr(),
                    (n_i32, VIT_HIDDEN_SIZE as i32),
                )?;
                self.launch_f32_to_bf16(
                    stream,
                    d_norm.device_ptr(),
                    d_bf16.device_ptr(),
                    total_patches * VIT_HIDDEN_SIZE,
                )?;
                self.cublas.gemm_bf16_f32(
                    blk.fc1_w.device_ptr(),
                    d_bf16.device_ptr(),
                    d_qkv_or_mlp.device_ptr(),
                    (VIT_INTERMEDIATE_SIZE as i32, n_i32, VIT_HIDDEN_SIZE as i32),
                )?;
                self.launch_add_bias_gelu_tanh(
                    stream,
                    d_qkv_or_mlp.device_ptr(),
                    blk.fc1_b.device_ptr(),
                    (n_i32, VIT_INTERMEDIATE_SIZE as i32),
                )?;
                self.launch_f32_to_bf16(
                    stream,
                    d_qkv_or_mlp.device_ptr(),
                    d_bf16.device_ptr(),
                    total_patches * VIT_INTERMEDIATE_SIZE,
                )?;
                self.cublas.gemm_bf16_f32(
                    blk.fc2_w.device_ptr(),
                    d_bf16.device_ptr(),
                    d_attn_or_proj.device_ptr(),
                    (VIT_HIDDEN_SIZE as i32, n_i32, VIT_INTERMEDIATE_SIZE as i32),
                )?;
                self.launch_add_bias_residual(
                    stream,
                    d_attn_or_proj.device_ptr(),
                    blk.fc2_b.device_ptr(),
                    d_x.device_ptr(),
                    d_x.device_ptr(),
                    (n_i32, VIT_HIDDEN_SIZE as i32),
                )?;
            }

            // 3. Patch merger (`use_postshuffle_norm = false`, pre-norm over 1152 then view as [N/4, 4608]).
            let m_merged_i32 = total_merged as i32;
            self.launch_layernorm(
                stream,
                d_x.device_ptr(),
                self.merger.norm_w.device_ptr(),
                self.merger.norm_b.device_ptr(),
                d_norm.device_ptr(),
                (n_i32, VIT_HIDDEN_SIZE as i32),
            )?;
            let _ = &mut d_norm;
            self.launch_f32_to_bf16(
                stream,
                d_norm.device_ptr(),
                d_bf16.device_ptr(),
                total_merged * VIT_MERGER_HIDDEN_SIZE,
            )?;
            self.cublas.gemm_bf16_f32(
                self.merger.fc1_w.device_ptr(),
                d_bf16.device_ptr(),
                d_qkv_or_mlp.device_ptr(),
                (
                    VIT_MERGER_HIDDEN_SIZE as i32,
                    m_merged_i32,
                    VIT_MERGER_HIDDEN_SIZE as i32,
                ),
            )?;
            self.launch_add_bias_gelu_exact(
                stream,
                d_qkv_or_mlp.device_ptr(),
                self.merger.fc1_b.device_ptr(),
                (m_merged_i32, VIT_MERGER_HIDDEN_SIZE as i32),
            )?;
            self.launch_f32_to_bf16(
                stream,
                d_qkv_or_mlp.device_ptr(),
                d_bf16.device_ptr(),
                total_merged * VIT_MERGER_HIDDEN_SIZE,
            )?;
            self.cublas.gemm_bf16_f32(
                self.merger.fc2_w.device_ptr(),
                d_bf16.device_ptr(),
                d_out.device_ptr(),
                (
                    VIT_OUT_HIDDEN_SIZE as i32,
                    m_merged_i32,
                    VIT_MERGER_HIDDEN_SIZE as i32,
                ),
            )?;
            self.launch_add_bias_residual(
                stream,
                d_out.device_ptr(),
                self.merger.fc2_b.device_ptr(),
                0,
                d_out.device_ptr(),
                (m_merged_i32, VIT_OUT_HIDDEN_SIZE as i32),
            )?;

            backend.synchronize()?;
            Ok((d_out, total_merged))
        }

        /// Encodes `images` through the 27-block ViT + 2x2 spatial merger and returns the
        /// concatenated `[total_merged_tokens, 2048]` F32 visual embeddings on CPU.
        pub fn encode_images(
            &self,
            backend: &CudaBackend,
            images: &[PreprocessedImage],
        ) -> anyhow::Result<Vec<f32>> {
            let (d_out, total_merged) = self.encode_images_to_device(backend, images)?;
            if total_merged == 0 {
                return Ok(Vec::new());
            }
            let total_floats = total_merged * VIT_OUT_HIDDEN_SIZE;
            let mut raw = vec![0u8; total_floats * 4];
            d_out.copy_to_host(&mut raw)?;
            let mut host = Vec::with_capacity(total_floats);
            for chunk in raw.chunks_exact(4) {
                host.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            Ok(host)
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
            // SAFETY: Parameter layout matches `f32_to_bf16_vec` in `qwen4_sm121.cu`.
            unsafe {
                self.kernels
                    .f32_to_bf16_vec
                    .launch((grid_x, 1, 1), (256, 1, 1), 0, stream, &mut args)?;
            }
            Ok(())
        }

        fn launch_layernorm(
            &self,
            stream: *mut c_void,
            x: u64,
            w: u64,
            b: u64,
            out: u64,
            dims: (i32, i32),
        ) -> anyhow::Result<()> {
            let mut p_x = x;
            let mut p_w = w;
            let mut p_b = b;
            let mut p_out = out;
            let (mut n, mut d) = dims;
            let mut eps = VIT_LAYER_NORM_EPS;
            let mut args: [*mut c_void; 7] = [
                ptr::from_mut(&mut p_x).cast(),
                ptr::from_mut(&mut p_w).cast(),
                ptr::from_mut(&mut p_b).cast(),
                ptr::from_mut(&mut p_out).cast(),
                ptr::from_mut(&mut n).cast(),
                ptr::from_mut(&mut d).cast(),
                ptr::from_mut(&mut eps).cast(),
            ];
            // SAFETY: Parameter layout matches `vit_layernorm_f32` in `qwen4_sm121.cu`.
            unsafe {
                self.kernels.vit_layernorm_f32.launch(
                    (n as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }
            Ok(())
        }

        fn launch_add_bias_gelu_tanh(
            &self,
            stream: *mut c_void,
            data: u64,
            bias: u64,
            dims: (i32, i32),
        ) -> anyhow::Result<()> {
            let mut p_data = data;
            let mut p_bias = bias;
            let (mut m, mut n_out) = dims;
            let mut args: [*mut c_void; 4] = [
                ptr::from_mut(&mut p_data).cast(),
                ptr::from_mut(&mut p_bias).cast(),
                ptr::from_mut(&mut m).cast(),
                ptr::from_mut(&mut n_out).cast(),
            ];
            let grid_x = ((m as usize) * (n_out as usize)).div_ceil(256) as u32;
            // SAFETY: Parameter layout matches `vit_add_bias_gelu_tanh_f32` in `qwen4_sm121.cu`.
            unsafe {
                self.kernels.vit_add_bias_gelu_tanh_f32.launch(
                    (grid_x, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }
            Ok(())
        }

        fn launch_add_bias_gelu_exact(
            &self,
            stream: *mut c_void,
            data: u64,
            bias: u64,
            dims: (i32, i32),
        ) -> anyhow::Result<()> {
            let mut p_data = data;
            let mut p_bias = bias;
            let (mut m, mut n_out) = dims;
            let mut args: [*mut c_void; 4] = [
                ptr::from_mut(&mut p_data).cast(),
                ptr::from_mut(&mut p_bias).cast(),
                ptr::from_mut(&mut m).cast(),
                ptr::from_mut(&mut n_out).cast(),
            ];
            let grid_x = ((m as usize) * (n_out as usize)).div_ceil(256) as u32;
            // SAFETY: Parameter layout matches `vit_add_bias_gelu_exact_f32` in `qwen4_sm121.cu`.
            unsafe {
                self.kernels.vit_add_bias_gelu_exact_f32.launch(
                    (grid_x, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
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
            // SAFETY: Parameter layout matches `vit_add_bias_residual_f32` in `qwen4_sm121.cu`.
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

        fn launch_2d_rope_attn(
            &self,
            stream: *mut c_void,
            qkv: u64,
            rope_cos_sin: (u64, u64),
            cu_seqlens: u64,
            attn_out: u64,
            counts: (i32, i32),
        ) -> anyhow::Result<()> {
            let mut p_qkv = qkv;
            let (mut p_cos, mut p_sin) = rope_cos_sin;
            let mut p_cu = cu_seqlens;
            let mut p_out = attn_out;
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
            // SAFETY: Parameter layout matches `vit_2d_rope_attn_f32` in `qwen4_sm121.cu`.
            unsafe {
                self.kernels.vit_2d_rope_attn_f32.launch(
                    (VIT_NUM_HEADS as u32, n_v as u32, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }
            Ok(())
        }
    }

    fn upload_f32(backend: &CudaBackend, values: &[f32]) -> anyhow::Result<DeviceBuffer> {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut buf = backend.alloc_device_bytes_raw(bytes.len())?;
        buf.copy_from_host(&bytes)?;
        Ok(buf)
    }

    fn upload_i32(backend: &CudaBackend, values: &[i32]) -> anyhow::Result<DeviceBuffer> {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut buf = backend.alloc_device_bytes_raw(bytes.len())?;
        buf.copy_from_host(&bytes)?;
        Ok(buf)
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
    fn smart_resize_preserves_aspect_ratio_and_factor_alignment() {
        // 1080p screenshot clamped to 1024x1024 max_pixels:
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

        // Small image upscaled to >= min_pixels:
        let (sh, sw) = smart_resize(
            64,
            64,
            VIT_SMART_RESIZE_FACTOR,
            VIT_DEFAULT_MIN_PIXELS,
            VIT_DEFAULT_MAX_PIXELS,
        );
        assert_eq!((sh, sw), (256, 256));

        // Mid-sized exact multiple untouched:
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
        // Build a 64x64 image (grid_h = 4, grid_w = 4 -> 2x2 merge blocks of 2x2 patches)
        // with distinct constant RGB color per 16x16 patch:
        //   R encodes patch_row * 60, G encodes patch_col * 60, B = 255.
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

        // Verify merge-block order (bh, bw, mh, mw) and [c=3, tp=2, ph=16, pw=16] layout:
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

                        // c=0 (R), tp=0 and tp=1:
                        assert!((patch[0] - exp_r).abs() < 1e-5);
                        assert!((patch[256] - exp_r).abs() < 1e-5);
                        // c=1 (G), tp=0 and tp=1:
                        assert!((patch[512] - exp_g).abs() < 1e-5);
                        assert!((patch[768] - exp_g).abs() < 1e-5);
                        // c=2 (B), tp=0 and tp=1:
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

        // Local file and file:// URL.
        let tmp_path = std::env::temp_dir().join(format!(
            "qwen4_vision_test_{}.png",
            std::process::id()
        ));
        std::fs::write(&tmp_path, &png).expect("write temp png failed");

        let from_path = load_image_from_url(tmp_path.to_str().unwrap()).expect("local path failed");
        assert_eq!(from_path, png);

        let file_url = format!("file://{}", tmp_path.display());
        let from_file_url = load_image_from_url(&file_url).expect("file:// URL failed");
        assert_eq!(from_file_url, png);
        let _ = std::fs::remove_file(&tmp_path);

        // Unsupported schemes rejected cleanly.
        let http_err = load_image_from_url("https://example.com/cat.png").unwrap_err();
        assert!(http_err.to_string().contains("unsupported image URL scheme"));

        let bad_mime = load_image_from_url("data:text/plain;base64,SGVsbG8=").unwrap_err();
        assert!(bad_mime.to_string().contains("unsupported data URI media type"));
    }

    #[test]
    fn interpolate_pos_embed_identity_at_48x48_and_bilinear_corners() {
        // Encode coordinate ramps into dim 0 (row) and dim 1 (col) of the 48x48 BF16 pos_embed table.
        let mut table = vec![0u16; VIT_NUM_POS_EMBED * VIT_HIDDEN_SIZE];
        for r in 0..VIT_POS_GRID_SIZE {
            for c in 0..VIT_POS_GRID_SIZE {
                let base = (r * VIT_POS_GRID_SIZE + c) * VIT_HIDDEN_SIZE;
                table[base] = f32_to_bf16_bits(r as f32);
                table[base + 1] = f32_to_bf16_bits(c as f32);
            }
        }

        // Exact 48x48 grid: must reproduce exact (r, c) coordinates in merge-block order.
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

        // 2x2 grid spans corners (0,0), (0,47), (47,0), (47,47) in exact (mh, mw) order.
        let small = interpolate_pos_embed(&table, (1, 2, 2));
        assert_eq!(small.len(), 4 * VIT_HIDDEN_SIZE);
        let expected_corners = [(0.0, 0.0), (0.0, 47.0), (47.0, 0.0), (47.0, 47.0)];
        for (i, &(er, ec)) in expected_corners.iter().enumerate() {
            assert!((small[i * VIT_HIDDEN_SIZE] - er).abs() < 1e-4);
            assert!((small[i * VIT_HIDDEN_SIZE + 1] - ec).abs() < 1e-4);
        }

        // 4x4 grid has linspace(0, 47, 4) = [0, 47/3, 94/3, 47]: bilinear interpolation of linear
        // ramp must reproduce exact linspace value (within BF16 quantization of table entries).
        let mid = interpolate_pos_embed(&table, (1, 4, 4));
        // Patch index 1 is (bh=0, bw=0, mh=0, mw=1) -> (row=0, col=47/3).
        let p1 = &mid[VIT_HIDDEN_SIZE..2 * VIT_HIDDEN_SIZE];
        assert!((p1[0] - 0.0).abs() < 1e-4);
        assert!((p1[1] - (47.0 / 3.0)).abs() < 0.05);
    }

    #[test]
    fn compute_vit_2d_rope_matches_merge_block_order_and_frequencies() {
        let (cos_tbl, sin_tbl) = compute_vit_2d_rope((1, 4, 4));
        assert_eq!(cos_tbl.len(), 16 * VIT_ROPE_HALF_DIM);
        assert_eq!(sin_tbl.len(), 16 * VIT_ROPE_HALF_DIM);

        // Patch 0 is (bh=0, bw=0, mh=0, mw=0) -> pos_h=0, pos_w=0 -> cos=1, sin=0 everywhere.
        for d in 0..VIT_ROPE_HALF_DIM {
            assert!((cos_tbl[d] - 1.0).abs() < 1e-6);
            assert!(sin_tbl[d].abs() < 1e-6);
        }

        // Patch 3 is (bh=0, bw=0, mh=1, mw=1) -> pos_h=1, pos_w=1.
        // Patch 4 is (bh=0, bw=1, mh=0, mw=0) -> pos_h=0, pos_w=2.
        let p4_cos = &cos_tbl[4 * VIT_ROPE_HALF_DIM..5 * VIT_ROPE_HALF_DIM];
        let p4_sin = &sin_tbl[4 * VIT_ROPE_HALF_DIM..5 * VIT_ROPE_HALF_DIM];
        // First 18 dims are pos_h = 0 -> cos=1, sin=0.
        for d in 0..VIT_ROPE_AXIS_DIM {
            assert!((p4_cos[d] - 1.0).abs() < 1e-6);
            assert!(p4_sin[d].abs() < 1e-6);
        }
        // Last 18 dims are pos_w = 2 with inv_freq[i] = 1 / 10000^(2i/36).
        for i in 0..VIT_ROPE_AXIS_DIM {
            let angle = 2.0 / VIT_ROPE_THETA.powf((2 * i) as f64 / (VIT_ROPE_HALF_DIM as f64));
            assert!((p4_cos[VIT_ROPE_AXIS_DIM + i] - angle.cos() as f32).abs() < 1e-5);
            assert!((p4_sin[VIT_ROPE_AXIS_DIM + i] - angle.sin() as f32).abs() < 1e-5);
        }

        // Unit norm check: cos^2 + sin^2 == 1 for all entries.
        for (&c, &s) in cos_tbl.iter().zip(sin_tbl.iter()) {
            assert!((c * c + s * s - 1.0).abs() < 1e-5);
        }
    }
}
