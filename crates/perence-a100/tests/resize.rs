use image::{DynamicImage, ImageFormat, Rgb, RgbImage};
use perence_a100::resize::prepare;
use qwen4_server::qwen4_vision::{VIT_DEFAULT_MAX_PIXELS, preprocess_image_bytes};
use std::io::Cursor;
use std::time::Instant;

fn picture(width: u32, height: u32, format: ImageFormat) -> Vec<u8> {
    let mut seed = width ^ (height << 16);
    let img = RgbImage::from_fn(width, height, |_, _| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let [_, a, b, c] = seed.to_le_bytes();
        Rgb([a, b, c])
    });
    let mut encoded = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(img)
        .write_to(&mut encoded, format)
        .unwrap();
    encoded.into_inner()
}

#[test]
fn inputs_use_device_resize_only_within_scratch_limits() {
    use image::imageops::{FilterType, resize};
    for (w, h, format) in [
        (400, 260, ImageFormat::Png),
        (1, 1, ImageFormat::Png),
        (11, 79, ImageFormat::WebP),
        (319, 278, ImageFormat::Jpeg),
        (287, 127, ImageFormat::Png),
        (320, 320, ImageFormat::Png),
        (64, 1000, ImageFormat::Jpeg),
        (1147, 971, ImageFormat::Jpeg),
        (3333, 2851, ImageFormat::Jpeg),
    ] {
        let data = picture(w, h, format);
        let rgb = image::load_from_memory(&data).unwrap().into_rgb8();
        let now = Instant::now();
        let reference = preprocess_image_bytes(&data, VIT_DEFAULT_MAX_PIXELS).unwrap();
        let base = now.elapsed();
        let now = Instant::now();
        let got = prepare(&data).unwrap();
        eprintln!(
            "{w}x{h} {format:?} original_us={} prepare_us={}",
            base.as_micros(),
            now.elapsed().as_micros()
        );
        assert_eq!(got.grid_thw, reference.grid_thw);
        let (_, gh, gw) = got.grid_thw;
        if w > 48 * gw as u32 || h > 48 * gh as u32 {
            let scaled = resize(&rgb, gw as u32 * 16, gh as u32 * 16, FilterType::CatmullRom);
            assert_eq!(got.rgb.dimensions(), scaled.dimensions());
            assert!(got.rgb.as_raw() == scaled.as_raw());
        } else {
            assert_eq!(got.rgb.dimensions(), (w, h));
            assert!(got.rgb.as_raw() == rgb.as_raw());
        }
    }
}

#[test]
fn crop_cannot_exceed_the_device_patch_budget() {
    assert!(prepare(&[]).is_err());
    assert!(prepare(b"not an image").is_err());
    assert!(prepare(&picture(1, 33001, ImageFormat::Png)).is_err());
}

#[cfg(feature = "ampere")]
#[test]
fn generate_vision_reference() -> std::io::Result<()> {
    use std::io::Write;
    let Ok(path) = std::env::var("A100_RGB_REFERENCE") else {
        return Ok(());
    };
    let mut out = std::io::BufWriter::new(std::fs::File::create_new(path)?);
    let mut cases = [
        (400, 260),
        (257, 129),
        (256, 256),
        (4096, 2048),
        (2400, 1200),
        (1024, 1024),
        (7, 9),
        (511, 777),
    ]
    .into_iter()
    .map(|(w, h)| picture(w, h, ImageFormat::Jpeg))
    .collect::<Vec<_>>();
    for name in [
        "crimson_running_shoes_side",
        "beige_trench_coat_front",
        "navy_denim_jacket_flaw",
    ] {
        cases.push(std::fs::read(format!(
            "../../benchmarks/pcific-bench/scenario-bench/fixtures/photos/{name}.png"
        ))?);
    }
    for data in cases {
        let rgb = image::load_from_memory(&data).unwrap().into_rgb8();
        let reference = preprocess_image_bytes(&data, VIT_DEFAULT_MAX_PIXELS).unwrap();
        let (_, h, w) = reference.grid_thw;
        let (sw, sh) = rgb.dimensions();
        if sh > 48 * h as u32 || sw > 48 * w as u32 {
            continue;
        }
        eprintln!("{sw}x{sh} grid={w}x{h}");
        out.write_all(bytemuck::cast_slice(&[sh, sw, h as u32, w as u32]))?;
        out.write_all(rgb.as_raw())?;
        out.write_all(bytemuck::cast_slice(&reference.patches_f32))?;
    }
    out.flush()
}

#[test]
fn consecutive_grids_keep_image_order_and_bound_work_between_cancellation_checks() {
    use perence_a100::resize::{Frame, batches};
    let mut images = Vec::new();
    for (count, h, w) in [
        (2, 8, 8),
        (5, 16, 16),
        (2, 16, 24),
        (1, 24, 16),
        (3, 32, 32),
        (2, 64, 64),
        (2, 8, 16),
    ] {
        for _ in 0..count {
            images.push(Frame {
                grid_thw: (1, h, w),
                rgb: RgbImage::new(1 + images.len() as u32, 1),
            });
        }
    }
    assert!(batches(&[], true).next().is_none());
    assert!(batches(&images, false).all(|group| group.len() == 1));
    let groups: Vec<_> = batches(&images, true).collect();
    assert_eq!(
        groups.iter().map(|v| v.len()).collect::<Vec<_>>(),
        [1, 1, 4, 1, 2, 1, 2, 1, 1, 1, 2]
    );
    assert!(
        groups
            .into_iter()
            .flatten()
            .zip(&images)
            .all(|(x, y)| std::ptr::eq(x, y))
    );
}
