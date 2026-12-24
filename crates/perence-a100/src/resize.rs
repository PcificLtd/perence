use anyhow::Result;
use image::RgbImage;
use qwen4_server::qwen4_vision::{
    VIT_DEFAULT_MAX_PIXELS, VIT_DEFAULT_MIN_PIXELS, VIT_PATCH_SIZE, VIT_SMART_RESIZE_FACTOR,
    smart_resize,
};
use zeroize::Zeroize;

fn axis(src: usize, dst: usize) -> Vec<(usize, Vec<f32>)> {
    let ratio = src as f32 / dst as f32;
    let scale = ratio.max(1.);
    (0..dst)
        .map(|i| {
            let center = (i as f32 + 0.5) * ratio;
            let start = ((center - 2. * scale).floor() as usize).min(src - 1);
            let end = ((center + 2. * scale).ceil() as usize).clamp(start + 1, src);
            let mut taps = Vec::with_capacity(end - start);
            let mut sum = 0.;
            for j in start..end {
                let x = ((j as f32 - (center - 0.5)) / scale).abs();
                let w = if x < 1. {
                    9. * x.powi(3) - 15. * x.powi(2) + 6.
                } else if x < 2. {
                    -3. * x.powi(3) + 15. * x.powi(2) - 24. * x + 12.
                } else {
                    0.
                } / 6.;
                sum += w;
                taps.push(w);
            }
            for t in &mut taps {
                *t /= sum;
            }
            (start, taps)
        })
        .collect()
}

fn resample(src: &RgbImage, width: u32, height: u32) -> RgbImage {
    let stride = src.width() as usize * 3;
    let xs = axis(src.width() as usize, width as usize);
    let ys = axis(src.height() as usize, height as usize);
    let mut dst = RgbImage::new(width, height);
    let mut row = vec![0f32; stride];
    for ((start, weights), out) in ys
        .iter()
        .zip(dst.as_mut().chunks_exact_mut(width as usize * 3))
    {
        row.fill(0.);
        for (j, &w) in weights.iter().enumerate() {
            let offset = (start + j) * stride;
            let input = &src.as_raw()[offset..offset + stride];
            for (y, &x) in row.iter_mut().zip(input) {
                *y += x as f32 * w;
            }
        }
        for ((k, taps), rgb) in xs.iter().zip(out.as_chunks_mut::<3>().0) {
            let mut pixel = [0f32; 3];
            for (&w, p) in taps.iter().zip(row[k * 3..].as_chunks::<3>().0) {
                for c in 0..3 {
                    pixel[c] += w * p[c];
                }
            }
            rgb.copy_from_slice(&pixel.map(|x| x.round() as u8));
        }
    }
    row.zeroize();
    dst
}

pub struct Frame {
    pub grid_thw: (usize, usize, usize),
    pub rgb: RgbImage,
}

impl Drop for Frame {
    fn drop(&mut self) {
        self.rgb.as_mut().zeroize();
    }
}

pub fn batches(frames: &[Frame], hopper: bool) -> impl Iterator<Item = &[Frame]> {
    frames
        .chunk_by(|a, b| a.grid_thw == b.grid_thw)
        .flat_map(move |group| {
            let (_, h, w) = group[0].grid_thw;
            let patches = h.saturating_mul(w);
            let count = if hopper && (128..=1024).contains(&patches) {
                (2048 / patches).min(4)
            } else {
                1
            };
            group.chunks(count)
        })
}

pub fn prepare(bytes: &[u8]) -> Result<Frame> {
    let mut rgb = image::load_from_memory(bytes)?.into_rgb8();
    let (w, h) = rgb.dimensions();
    let (dh, dw) = smart_resize(
        h,
        w,
        VIT_SMART_RESIZE_FACTOR,
        VIT_DEFAULT_MIN_PIXELS,
        VIT_DEFAULT_MAX_PIXELS,
    );
    if w == 0 || h == 0 || u64::from(dw) * u64::from(dh) > VIT_DEFAULT_MAX_PIXELS {
        rgb.as_mut().zeroize();
        anyhow::bail!("unsupported image dimensions");
    }
    if w > 3 * dw || h > 3 * dh {
        let target = resample(&rgb, dw, dh);
        rgb.as_mut().zeroize();
        rgb = target;
    }
    Ok(Frame {
        grid_thw: (
            1,
            dh as usize / VIT_PATCH_SIZE,
            dw as usize / VIT_PATCH_SIZE,
        ),
        rgb,
    })
}
