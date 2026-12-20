use std::io::Cursor;

use anyhow::{Context, Result, bail};
use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD, URL_SAFE};
use image::imageops::FilterType;
use image::{DynamicImage, GenericImageView, ImageFormat, ImageReader};
use serde_json::Value;

pub const TILE_SIZE: u32 = 40;
pub const NATIVE_PATCH_SIZE: u32 = 20;
pub const MERGE_SIZE: u32 = 2;
pub const DEFAULT_MAX_TILES: usize = 1600;
pub const IMAGE_PLACEHOLDER_TOKEN_ID: u32 = 200_054;

#[derive(Debug, Clone, PartialEq)]
pub struct VisionConfig {
    pub tile_size: u32,
    pub patch_size: u32,
    pub merge_size: u32,
    pub max_tiles: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub rescale_factor: f32,
    pub pad_value: f32,
    pub checker_size: u32,
    pub checker_light: u8,
    pub checker_dark: u8,
}

impl Default for VisionConfig {
    fn default() -> Self {
        Self {
            tile_size: TILE_SIZE,
            patch_size: NATIVE_PATCH_SIZE,
            merge_size: MERGE_SIZE,
            max_tiles: DEFAULT_MAX_TILES,
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
            rescale_factor: 1.0 / 255.0,
            pad_value: -1.0,
            checker_size: 8,
            checker_light: 204,
            checker_dark: 153,
        }
    }
}

impl VisionConfig {
    pub fn validate(&self) -> Result<()> {
        if self.patch_size == 0 || self.tile_size == 0 || self.merge_size == 0 {
            bail!("tile_size, patch_size, and merge_size must be positive");
        }
        if self.tile_size != self.patch_size * self.merge_size {
            bail!(
                "tile_size ({}) must equal patch_size * merge_size ({} * {})",
                self.tile_size,
                self.patch_size,
                self.merge_size
            );
        }
        if self.checker_size == 0 {
            bail!("checker_size must be positive");
        }
        if self.max_tiles == 0 {
            bail!("max_tiles must be positive");
        }
        for c in 0..3 {
            if !self.std[c].is_finite() || self.std[c] == 0.0 {
                bail!("std[{c}] must be finite and non-zero");
            }
            if !self.mean[c].is_finite()
                || !self.rescale_factor.is_finite()
                || !self.pad_value.is_finite()
            {
                bail!("mean, rescale_factor, and pad_value must be finite");
            }
        }
        Ok(())
    }

    pub fn from_processor_config_json(text: &str) -> Result<Self> {
        let root: Value =
            serde_json::from_str(text).context("failed to parse processor_config.json")?;
        let proc = root.get("image_processor").unwrap_or(&root);
        let mut config = Self::default();
        if let Some(mean) = proc.get("image_mean").and_then(Value::as_array) {
            for (c, entry) in mean.iter().take(3).enumerate() {
                config.mean[c] = entry.as_f64().context("image_mean entry is not a number")? as f32;
            }
        }
        if let Some(std) = proc.get("image_std").and_then(Value::as_array) {
            for (c, entry) in std.iter().take(3).enumerate() {
                config.std[c] = entry.as_f64().context("image_std entry is not a number")? as f32;
            }
        }
        if let Some(size) = proc.get("size") {
            let w = size.get("width").and_then(Value::as_u64);
            let h = size.get("height").and_then(Value::as_u64);
            if let (Some(w), Some(h)) = (w, h) {
                if w != h {
                    bail!("processor size must be square, got {w}x{h}");
                }
                config.tile_size =
                    u32::try_from(w).context("processor tile width overflows u32")?;
            }
        }
        if let Some(f) = proc.get("rescale_factor").and_then(Value::as_f64) {
            config.rescale_factor = f as f32;
        }
        config.validate()?;
        Ok(config)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ProcessedImage {
    pub patches: Vec<Vec<f32>>,
    pub patches_h: usize,
    pub patches_w: usize,
    pub tiles_h: usize,
    pub tiles_w: usize,
    pub width: u32,
    pub height: u32,
    pub resized_width: u32,
    pub resized_height: u32,
    pub padded_width: u32,
    pub padded_height: u32,
    pub placeholder_token_ids: Vec<u32>,
}

impl ProcessedImage {
    pub fn num_patches(&self) -> usize {
        self.patches.len()
    }

    pub fn num_placeholder_tokens(&self) -> usize {
        self.placeholder_token_ids.len()
    }

    pub fn tile_patch_indices(&self, tile_h: usize, tile_w: usize) -> [usize; 4] {
        let base_h = tile_h * 2;
        let base_w = tile_w * 2;
        [
            base_h * self.patches_w + base_w,
            base_h * self.patches_w + base_w + 1,
            (base_h + 1) * self.patches_w + base_w,
            (base_h + 1) * self.patches_w + base_w + 1,
        ]
    }
}

fn ceil_div(value: u32, divisor: u32) -> u32 {
    value.div_ceil(divisor.max(1))
}

pub fn downscale_dimensions(
    width: u32,
    height: u32,
    tile_size: u32,
    max_tiles: usize,
) -> (u32, u32) {
    let tile_count = |w: u32, h: u32| -> usize {
        (ceil_div(w, tile_size) as usize) * (ceil_div(h, tile_size) as usize)
    };
    let tiles = tile_count(width, height);
    if tiles <= max_tiles || tiles == 0 {
        return (width, height);
    }
    let scale = (max_tiles as f64 / tiles as f64).sqrt();
    let mut new_w = ((width as f64 * scale).floor() as u32).max(1);
    let mut new_h = ((height as f64 * scale).floor() as u32).max(1);
    while tile_count(new_w, new_h) > max_tiles {
        if new_w >= new_h && new_w > 1 {
            new_w -= 1;
        } else if new_h > 1 {
            new_h -= 1;
        } else {
            break;
        }
    }
    (new_w, new_h)
}

fn composite_alpha(width: u32, height: u32, rgba: &[u8], config: &VisionConfig) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 4;
            let alpha = u32::from(rgba[idx + 3]);
            let cell = ((x as u32) / config.checker_size + (y as u32) / config.checker_size) % 2;
            let bg = if cell == 0 {
                u32::from(config.checker_light)
            } else {
                u32::from(config.checker_dark)
            };
            for c in 0..3 {
                let fg = u32::from(rgba[idx + c]);
                let out = (fg * alpha + bg * (255 - alpha) + 127) / 255;
                rgb[(y * w + x) * 3 + c] = out as u8;
            }
        }
    }
    rgb
}

fn resize_rgb(rgb: &[u8], width: u32, height: u32, new_width: u32, new_height: u32) -> Vec<u8> {
    let buffer = image::RgbImage::from_raw(width, height, rgb.to_vec())
        .expect("rgb buffer length matches dimensions");
    DynamicImage::ImageRgb8(buffer)
        .resize_exact(new_width, new_height, FilterType::CatmullRom)
        .to_rgb8()
        .into_raw()
}

pub fn preprocess_rgba(
    width: u32,
    height: u32,
    rgba: &[u8],
    config: &VisionConfig,
) -> Result<ProcessedImage> {
    config.validate()?;
    if width == 0 || height == 0 {
        bail!("image dimensions must be positive, got {width}x{height}");
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .context("image dimensions overflow usize")?;
    if rgba.len() != expected {
        bail!(
            "rgba buffer has {} bytes, expected {expected} for {width}x{height}",
            rgba.len()
        );
    }

    let rgb = composite_alpha(width, height, rgba, config);
    let tiles_before = (ceil_div(width, config.tile_size) as usize)
        * (ceil_div(height, config.tile_size) as usize);
    let (resized_width, resized_height) = if tiles_before > config.max_tiles {
        downscale_dimensions(width, height, config.tile_size, config.max_tiles)
    } else {
        (width, height)
    };
    let resized_rgb = if (resized_width, resized_height) != (width, height) {
        resize_rgb(&rgb, width, height, resized_width, resized_height)
    } else {
        rgb
    };

    let padded_width = ceil_div(resized_width, config.tile_size) * config.tile_size;
    let padded_height = ceil_div(resized_height, config.tile_size) * config.tile_size;
    let tiles_w = (padded_width / config.tile_size) as usize;
    let tiles_h = (padded_height / config.tile_size) as usize;
    let patches_w = (padded_width / config.patch_size) as usize;
    let patches_h = (padded_height / config.patch_size) as usize;

    let patch = config.patch_size as usize;
    let mut patches: Vec<Vec<f32>> = Vec::with_capacity(patches_h * patches_w);
    for patch_row in 0..patches_h {
        for patch_col in 0..patches_w {
            let mut values = vec![0.0f32; 3 * patch * patch];
            for y in 0..patch {
                let gy = patch_row * patch + y;
                for x in 0..patch {
                    let gx = patch_col * patch + x;
                    let inside = (gx as u32) < resized_width && (gy as u32) < resized_height;
                    for c in 0..3 {
                        let raw = if inside {
                            resized_rgb[(gy * resized_width as usize + gx) * 3 + c] as f32
                        } else {
                            config.pad_value
                        };
                        values[(y * patch + x) * 3 + c] =
                            (raw * config.rescale_factor - config.mean[c]) / config.std[c];
                    }
                }
            }
            patches.push(values);
        }
    }

    Ok(ProcessedImage {
        patches,
        patches_h,
        patches_w,
        tiles_h,
        tiles_w,
        width,
        height,
        resized_width,
        resized_height,
        padded_width,
        padded_height,
        placeholder_token_ids: vec![IMAGE_PLACEHOLDER_TOKEN_ID; tiles_h * tiles_w],
    })
}

pub fn preprocess_dynamic_image(
    image: &DynamicImage,
    config: &VisionConfig,
) -> Result<ProcessedImage> {
    let (width, height) = image.dimensions();
    let rgba = image.to_rgba8();
    preprocess_rgba(width, height, rgba.as_raw(), config)
}

pub fn preprocess_image_bytes(bytes: &[u8], config: &VisionConfig) -> Result<ProcessedImage> {
    let image = image::load_from_memory(bytes).context("failed to decode image bytes")?;
    preprocess_dynamic_image(&image, config)
}

fn decode_data_url(url: &str) -> Result<(Option<ImageFormat>, Vec<u8>)> {
    let rest = url
        .strip_prefix("data:")
        .context("expected a data: URL (data:image/png;base64,...)")?;
    let (meta, data) = rest
        .split_once(',')
        .context("data URL is missing the ',' separator")?;
    if !meta.to_ascii_lowercase().contains("base64") {
        bail!("only base64-encoded data URLs are supported");
    }
    let mime = meta
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let format = match mime.as_str() {
        "image/png" => Some(ImageFormat::Png),
        "image/jpeg" => Some(ImageFormat::Jpeg),
        "image/webp" => Some(ImageFormat::WebP),
        "" => None,
        other => bail!("unsupported data URL media type {other:?} (expected png, jpeg, or webp)"),
    };
    let payload = data.trim();
    let decoded = STANDARD
        .decode(payload)
        .or_else(|_| URL_SAFE.decode(payload))
        .context("failed to base64-decode data URL payload")?;
    Ok((format, decoded))
}

pub fn preprocess_data_url(url: &str, config: &VisionConfig) -> Result<ProcessedImage> {
    let (format, bytes) = decode_data_url(url)?;
    let reader = match format {
        Some(fmt) => ImageReader::with_format(Cursor::new(bytes), fmt),
        None => ImageReader::new(Cursor::new(bytes)).with_guessed_format()?,
    };
    let image = reader.decode().context("failed to decode data URL image")?;
    preprocess_dynamic_image(&image, config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::RgbaImage;

    fn pattern_70x50() -> (u32, u32, Vec<u8>) {
        let (w, h) = (70u32, 50u32);
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                rgba[i] = ((x * 3 + y * 5) % 256) as u8;
                rgba[i + 1] = ((x * 7 + y * 11 + 40) % 256) as u8;
                rgba[i + 2] = ((x * 13 + y * 17 + 80) % 256) as u8;
                rgba[i + 3] = if x < 16 {
                    0
                } else if x < 32 {
                    128
                } else if x < 48 {
                    255
                } else {
                    ((x * 4) % 256) as u8
                };
            }
        }
        (w, h, rgba)
    }

    fn assert_close(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() < 1e-5,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn golden_pixel_parity_70x50_rgba() {
        let config = VisionConfig::default();
        let (w, h, rgba) = pattern_70x50();
        let out = preprocess_rgba(w, h, &rgba, &config).unwrap();

        assert_eq!((out.width, out.height), (70, 50));
        assert_eq!((out.resized_width, out.resized_height), (70, 50));
        assert_eq!((out.padded_width, out.padded_height), (80, 80));
        assert_eq!((out.tiles_h, out.tiles_w), (2, 2));
        assert_eq!((out.patches_h, out.patches_w), (4, 4));
        assert_eq!(out.num_patches(), 16);
        assert!(out.patches.iter().all(|p| p.len() == 1200));
        assert_eq!(
            out.placeholder_token_ids,
            vec![IMAGE_PLACEHOLDER_TOKEN_ID; 4]
        );
        assert_eq!(out.tile_patch_indices(0, 1), [2, 3, 6, 7]);
        assert_eq!(out.tile_patch_indices(1, 0), [8, 9, 12, 13]);

        assert_close(out.patches[0][0], 0.600_000_14);
        assert_close(out.patches[0][1], 0.600_000_14);
        assert_close(out.patches[0][2], 0.600_000_14);
        assert_close(out.patches[0][9 * 3], 0.200_000_05);

        assert_close(out.patches[1][0], 0.035_294_175);
        assert_close(out.patches[1][1], 0.505_882_5);
        assert_close(out.patches[1][2], 0.129_411_82);

        assert_close(out.patches[2][0], -0.058_823_466);
        assert_close(out.patches[2][1], -0.498_039_2);
        assert_close(out.patches[2][2], -0.309_803_9);

        assert_close(out.patches[8][600], -1.007_843_1);
        assert_close(out.patches[8][601], -1.007_843_1);
        assert_close(out.patches[15][1197], -1.007_843_1);
    }

    #[test]
    fn checkerboard_cells_and_alpha_identity() {
        let (w, h) = (20u32, 20u32);
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for px in rgba.chunks_exact_mut(4) {
            px[0] = 10;
            px[1] = 20;
            px[2] = 30;
            px[3] = 0;
        }
        let out = preprocess_rgba(w, h, &rgba, &VisionConfig::default()).unwrap();
        assert_close(out.patches[0][0], 0.600_000_14);
        assert_close(out.patches[0][8 * 3], 0.200_000_05);
        assert_close(out.patches[0][(8 * 20) * 3], 0.200_000_05);

        let mut opaque = vec![0u8; (w * h * 4) as usize];
        for px in opaque.chunks_exact_mut(4) {
            px[0] = 255;
            px[1] = 0;
            px[2] = 128;
            px[3] = 255;
        }
        let out = preprocess_rgba(w, h, &opaque, &VisionConfig::default()).unwrap();
        assert_close(out.patches[0][0], 1.0);
        assert_close(out.patches[0][1], -1.0);
        assert_close(out.patches[0][2], (128.0 / 255.0 - 0.5) / 0.5);
    }

    #[test]
    fn downscale_to_max_tiles_preserves_aspect() {
        assert_eq!(downscale_dimensions(70, 50, 40, 1600), (70, 50));
        assert_eq!(downscale_dimensions(2000, 2000, 40, 1600), (1600, 1600));
        assert_eq!(downscale_dimensions(4000, 1000, 40, 1600), (3200, 800));

        let config = VisionConfig {
            max_tiles: 4,
            ..VisionConfig::default()
        };
        let (w, h) = (200u32, 200u32);
        let mut rgba = vec![200u8; (w * h * 4) as usize];
        for px in rgba.chunks_exact_mut(4) {
            px[3] = 255;
        }
        let out = preprocess_rgba(w, h, &rgba, &config).unwrap();
        assert_eq!((out.resized_width, out.resized_height), (80, 80));
        assert_eq!((out.tiles_h, out.tiles_w), (2, 2));
        assert_eq!(out.num_placeholder_tokens(), 4);
        assert_eq!(out.num_patches(), 16);
    }

    #[test]
    fn data_url_png_matches_raw_rgba_path() {
        let config = VisionConfig::default();
        let (w, h, rgba) = pattern_70x50();
        let raw = preprocess_rgba(w, h, &rgba, &config).unwrap();

        let img = RgbaImage::from_raw(w, h, rgba.clone()).unwrap();
        let mut png_bytes = Vec::new();
        DynamicImage::ImageRgba8(img)
            .write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)
            .unwrap();
        let url = format!("data:image/png;base64,{}", STANDARD.encode(&png_bytes));
        let via_url = preprocess_data_url(&url, &config).unwrap();
        assert_eq!(via_url.patches.len(), raw.patches.len());
        assert_close(via_url.patches[1][0], raw.patches[1][0]);
        assert_close(via_url.patches[15][1197], raw.patches[15][1197]);

        let via_bytes = preprocess_image_bytes(&png_bytes, &config).unwrap();
        assert_close(via_bytes.patches[2][0], raw.patches[2][0]);
    }

    #[test]
    fn config_from_processor_json_and_validation_errors() {
        let text = r#"{
            "image_processor": {
                "do_convert_rgb": true,
                "do_normalize": true,
                "do_rescale": true,
                "image_mean": [0.5, 0.5, 0.5],
                "image_processor_type": "Inkling2ImageProcessor",
                "image_std": [0.5, 0.5, 0.5],
                "rescale_factor": 0.00392156862745098,
                "size": {"height": 40, "width": 40}
            },
            "image_token": "<|unused_200054|>",
            "processor_class": "Inkling2Processor"
        }"#;
        let config = VisionConfig::from_processor_config_json(text).unwrap();
        assert_eq!(config.tile_size, 40);
        assert_eq!(config.mean, [0.5, 0.5, 0.5]);
        assert_eq!(config.std, [0.5, 0.5, 0.5]);
        assert_eq!(config.max_tiles, DEFAULT_MAX_TILES);

        let bad_std = VisionConfig {
            std: [0.5, 0.0, 0.5],
            ..VisionConfig::default()
        };
        assert!(preprocess_rgba(4, 4, &[0u8; 64], &bad_std).is_err());
        assert!(preprocess_rgba(4, 4, &[0u8; 10], &config).is_err());
        assert!(preprocess_rgba(0, 4, &[], &config).is_err());
        assert!(preprocess_data_url("https://example.com/x.png", &config).is_err());
        assert!(preprocess_data_url("data:image/png,abc", &config).is_err());
        assert!(preprocess_data_url("data:image/gif;base64,R0lGODlh", &config).is_err());
    }
}
