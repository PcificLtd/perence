use anyhow::Result;
#[cfg(any(feature = "cuda", test))]
use anyhow::ensure;

#[cfg(feature = "cuda")]
use crate::contracts::DeviceInfo;
use crate::contracts::{ImageInput, VisionPatchBatch};
#[cfg(feature = "cuda")]
use crate::model_config::VISION_PATCH;
#[cfg(feature = "cuda")]
use std::ffi::{c_char, c_void};
#[cfg(any(feature = "cuda", test))]
use zeroize::Zeroizing;

#[cfg(feature = "cuda")]
pub type H200Status = i32;

#[cfg(feature = "cuda")]
pub const H200_OK: H200Status = 0;

#[cfg(feature = "cuda")]
#[repr(C)]
pub struct H200DeviceInfoRaw {
    pub name: [c_char; 64],
    pub compute_major: u32,
    pub compute_minor: u32,
    pub sm_count: u32,
    pub total_memory_bytes: u64,
    pub free_memory_bytes: u64,
    pub persisting_l2_max: u64,
    pub green_ctx_sm_granularity: u32,
    pub nvlink_peer_access: i32,
    pub nvlink_multicast_capable: i32,
    pub nvml_power_mw: u32,
    pub nvml_power_valid: i32,
    pub jpeg_engine_count: u32,
    pub physical_l2_bytes: u64,
    pub access_policy_max_window_bytes: u64,
    pub persisting_l2_limit_bytes: u64,
    pub access_policy_window_bytes: u64,
}

#[cfg(feature = "cuda")]
impl Default for H200DeviceInfoRaw {
    fn default() -> Self {
        Self {
            name: [0; 64],
            compute_major: 0,
            compute_minor: 0,
            sm_count: 0,
            total_memory_bytes: 0,
            free_memory_bytes: 0,
            persisting_l2_max: 0,
            green_ctx_sm_granularity: 0,
            nvlink_peer_access: 0,
            nvlink_multicast_capable: 0,
            nvml_power_mw: 0,
            nvml_power_valid: 0,
            jpeg_engine_count: 0,
            physical_l2_bytes: 0,
            access_policy_max_window_bytes: 0,
            persisting_l2_limit_bytes: 0,
            access_policy_window_bytes: 0,
        }
    }
}

#[cfg(feature = "cuda")]
#[repr(C)]
pub struct H200JpegView {
    pub data: *const u8,
    pub bytes: usize,
    pub width: u32,
    pub height: u32,
}

#[cfg(feature = "cuda")]
#[repr(C)]
pub struct H200ImageView {
    pub rgb: *mut u8,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub used_hardware: i32,
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    pub fn h200_query_device_info(device: i32, out: *mut H200DeviceInfoRaw) -> H200Status;
    pub fn h200_query_nvlink_peer(device: i32, peer: i32, can_access: *mut i32) -> H200Status;
    pub fn h200_nvjpeg_decode_batch(
        images: *const H200JpegView,
        count: usize,
        outputs: *mut H200ImageView,
        stream: *mut c_void,
    ) -> H200Status;
    pub fn h200_bilinear_patchify(
        input: *const u8,
        width: i32,
        height: i32,
        input_stride: usize,
        output: *mut u16,
        output_width: i32,
        output_height: i32,
        patch: i32,
        stream: *mut c_void,
    ) -> H200Status;
}

pub fn decode_and_patchify(
    images: Vec<ImageInput>,
    device: i32,
    stream: usize,
) -> Result<Vec<VisionPatchBatch>> {
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (images, device, stream);
        anyhow::bail!("native vision preprocessing requires the cuda feature")
    }
    #[cfg(feature = "cuda")]
    {
        decode_and_patchify_native(images, device, stream)
    }
}

#[cfg(feature = "cuda")]
#[link(name = "cudart")]
unsafe extern "C" {
    fn cudaSetDevice(device: i32) -> i32;
    fn cudaMalloc(pointer: *mut *mut c_void, bytes: usize) -> i32;
    fn cudaFree(pointer: *mut c_void) -> i32;
    fn cudaMemsetAsync(pointer: *mut c_void, value: i32, bytes: usize, stream: *mut c_void) -> i32;
    fn cudaStreamSynchronize(stream: *mut c_void) -> i32;
    fn cudaMemcpy(destination: *mut c_void, source: *const c_void, bytes: usize, kind: i32) -> i32;
}

#[cfg(feature = "cuda")]
fn check_cuda(status: i32, operation: &str) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        anyhow::bail!("{operation} failed with status {status}")
    }
}

#[cfg(feature = "cuda")]
fn finish_cleanup<T>(
    result: Result<T>,
    cleanups: impl IntoIterator<Item = Result<()>>,
) -> Result<T> {
    let mut failures = Vec::new();
    for cleanup in cleanups {
        if let Err(error) = cleanup {
            failures.push(format!("{error:#}"));
        }
    }
    match result {
        Ok(value) if failures.is_empty() => Ok(value),
        Ok(_) => anyhow::bail!(failures.join("; ")),
        Err(error) => {
            failures.insert(0, format!("{error:#}"));
            anyhow::bail!(failures.join("; "))
        }
    }
}

#[cfg(feature = "cuda")]
struct CudaDeviceBuffer {
    pointer: *mut c_void,
    bytes: usize,
    device: i32,
    stream: usize,
}

#[cfg(feature = "cuda")]
impl CudaDeviceBuffer {
    fn new(bytes: usize, device: i32, stream: usize) -> Result<Self> {
        ensure!(bytes > 0, "vision device allocation cannot be empty");
        check_cuda(unsafe { cudaSetDevice(device) }, "cudaSetDevice")?;
        let mut pointer = std::ptr::null_mut();
        check_cuda(
            unsafe { cudaMalloc(&mut pointer, bytes) },
            "vision cudaMalloc",
        )?;
        ensure!(!pointer.is_null(), "vision cudaMalloc returned null");
        Ok(Self {
            pointer,
            bytes,
            device,
            stream,
        })
    }

    fn scrub(&self) -> Result<()> {
        if self.pointer.is_null() {
            return Ok(());
        }
        check_cuda(unsafe { cudaSetDevice(self.device) }, "cudaSetDevice")?;
        check_cuda(
            unsafe { cudaMemsetAsync(self.pointer, 0, self.bytes, self.stream as *mut c_void) },
            "vision cudaMemsetAsync",
        )?;
        check_cuda(
            unsafe { cudaStreamSynchronize(self.stream as *mut c_void) },
            "vision cudaStreamSynchronize",
        )
    }

    fn close(mut self) -> Result<()> {
        self.scrub()?;
        let pointer = std::mem::replace(&mut self.pointer, std::ptr::null_mut());
        if pointer.is_null() {
            return Ok(());
        }
        check_cuda(unsafe { cudaFree(pointer) }, "vision cudaFree")
    }
}

#[cfg(feature = "cuda")]
impl Drop for CudaDeviceBuffer {
    fn drop(&mut self) {
        if self.pointer.is_null() {
            return;
        }
        if self.scrub().is_err() {
            return;
        }
        let pointer = std::mem::replace(&mut self.pointer, std::ptr::null_mut());
        let _ = check_cuda(unsafe { cudaFree(pointer) }, "vision cudaFree");
    }
}

#[cfg(feature = "cuda")]
fn copy_cuda(
    destination: *mut c_void,
    source: *const c_void,
    bytes: usize,
    kind: i32,
    device: i32,
) -> Result<()> {
    check_cuda(unsafe { cudaSetDevice(device) }, "cudaSetDevice")?;
    check_cuda(
        unsafe { cudaMemcpy(destination, source, bytes, kind) },
        "vision cudaMemcpy",
    )
}

#[cfg(feature = "cuda")]
struct PatchifyGeometry {
    width: u32,
    height: u32,
    stride: u32,
    output_width: u32,
    output_height: u32,
}

#[cfg(feature = "cuda")]
fn patchify_decoded(
    decoded: &CudaDeviceBuffer,
    geometry: PatchifyGeometry,
    device: i32,
    stream: usize,
) -> Result<VisionPatchBatch> {
    let PatchifyGeometry {
        width,
        height,
        stride,
        output_width,
        output_height,
    } = geometry;
    let values = (output_width as usize)
        .checked_mul(output_height as usize)
        .and_then(|value| value.checked_mul(3))
        .ok_or_else(|| anyhow::anyhow!("vision patch length overflow"))?;
    let output_bytes = values
        .checked_mul(2)
        .ok_or_else(|| anyhow::anyhow!("vision patch byte length overflow"))?;
    let output = CudaDeviceBuffer::new(output_bytes, device, stream)?;
    let result = (|| {
        check(unsafe {
            h200_bilinear_patchify(
                decoded.pointer.cast(),
                i32::try_from(width)?,
                i32::try_from(height)?,
                stride as usize,
                output.pointer.cast(),
                i32::try_from(output_width)?,
                i32::try_from(output_height)?,
                i32::try_from(VISION_PATCH)?,
                stream as *mut c_void,
            )
        })?;
        check_cuda(
            unsafe { cudaStreamSynchronize(stream as *mut c_void) },
            "vision patchify cudaStreamSynchronize",
        )?;
        let mut host = Zeroizing::new(vec![0u16; values]);
        copy_cuda(
            host.as_mut_ptr().cast(),
            output.pointer,
            output_bytes,
            2,
            device,
        )?;
        VisionPatchBatch::new(output_width, output_height, host)
    })();
    finish_cleanup(result, [output.close()])
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn decode_host_rgb_padded(image: &ImageInput) -> Result<(Zeroizing<Vec<u8>>, u32)> {
    let (stride, bytes) = crate::contracts::decoded_image_layout(image.width, image.height)?;
    let decoded = image::load_from_memory(&image.bytes)
        .map_err(|error| anyhow::anyhow!("host image decode failed: {error}"))?;
    use image::DynamicImage;
    use zeroize::Zeroize;
    let dimensions = (decoded.width(), decoded.height());
    let has_alpha = decoded.color().has_alpha();
    let raw = match decoded {
        DynamicImage::ImageRgb8(rgb) => Zeroizing::new(rgb.into_raw()),
        DynamicImage::ImageRgba8(rgba) => Zeroizing::new(rgba.into_raw()),
        other => {
            let converted = Zeroizing::new(if has_alpha {
                other.to_rgba8().into_raw()
            } else {
                other.to_rgb8().into_raw()
            });
            match other {
                DynamicImage::ImageLuma16(buffer) => buffer.into_raw().zeroize(),
                DynamicImage::ImageLumaA16(buffer) => buffer.into_raw().zeroize(),
                DynamicImage::ImageRgb16(buffer) => buffer.into_raw().zeroize(),
                DynamicImage::ImageRgba16(buffer) => buffer.into_raw().zeroize(),
                DynamicImage::ImageRgb32F(buffer) => buffer.into_raw().zeroize(),
                DynamicImage::ImageRgba32F(buffer) => buffer.into_raw().zeroize(),
                bytes => bytes.into_bytes().zeroize(),
            }
            converted
        }
    };
    ensure!(
        dimensions == (image.width, image.height),
        "decoded image dimensions do not match declared dimensions"
    );
    let row_bytes = image.width as usize * 3;
    let mut padded = Zeroizing::new(vec![0u8; bytes]);
    let source_width = image.width as usize * if has_alpha { 4 } else { 3 };
    for (src, dst) in raw
        .chunks_exact(source_width)
        .zip(padded.chunks_exact_mut(stride as usize))
    {
        if has_alpha {
            for (rgba, rgb) in src
                .as_chunks::<4>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<3>().0)
            {
                let alpha = u32::from(rgba[3]);
                for (target, &value) in rgb.iter_mut().zip(rgba) {
                    *target = ((u32::from(value) * alpha + 255 * (255 - alpha) + 127) / 255) as u8;
                }
            }
        } else {
            dst[..row_bytes].copy_from_slice(src);
        }
    }
    Ok((padded, stride))
}

#[cfg(feature = "cuda")]
fn decode_and_patchify_native(
    images: Vec<ImageInput>,
    device: i32,
    stream: usize,
) -> Result<Vec<VisionPatchBatch>> {
    ensure!(!images.is_empty(), "invalid vision decode batch size");
    crate::contracts::validate_image_batch(&images)?;
    for image in &images {
        image.validate()?;
    }
    let mut decoded = Vec::with_capacity(images.len());
    let mut strides = Vec::with_capacity(images.len());
    let result = (|| {
        for image in &images {
            let (stride, bytes) =
                crate::contracts::decoded_image_layout(image.width, image.height)?;
            decoded.push(CudaDeviceBuffer::new(bytes, device, stream)?);
            strides.push(stride);
        }
        let mut jpeg_indices = Vec::new();
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        for (index, image) in images.iter().enumerate() {
            let buffer = &decoded[index];
            let stride = strides[index];
            if image.needs_host_decode {
                let (padded, host_stride) = decode_host_rgb_padded(image)?;
                ensure!(host_stride == stride, "host decoded stride mismatch");
                copy_cuda(
                    buffer.pointer,
                    padded.as_ptr().cast(),
                    padded.len(),
                    1,
                    device,
                )?;
                continue;
            }
            jpeg_indices.push(index);
            inputs.push(H200JpegView {
                data: image.bytes.as_ptr(),
                bytes: image.bytes.len(),
                width: image.width,
                height: image.height,
            });
            outputs.push(H200ImageView {
                rgb: buffer.pointer.cast(),
                width: image.width,
                height: image.height,
                stride,
                used_hardware: 0,
            });
        }
        if !inputs.is_empty() {
            check(unsafe {
                h200_nvjpeg_decode_batch(
                    inputs.as_ptr(),
                    inputs.len(),
                    outputs.as_mut_ptr(),
                    stream as *mut c_void,
                )
            })?;
            for ((index, output), stride) in jpeg_indices
                .iter()
                .zip(&outputs)
                .zip(jpeg_indices.iter().map(|&idx| &strides[idx]))
            {
                let image = &images[*index];
                let buffer = &decoded[*index];
                ensure!(
                    output.width == image.width
                        && output.height == image.height
                        && output.stride == *stride
                        && output.rgb == buffer.pointer.cast()
                        && (output.used_hardware == 0 || output.used_hardware == 1),
                    "nvJPEG returned an inconsistent image view"
                );
            }
        }
        let mut batches = Vec::with_capacity(images.len());
        for ((image, buffer), stride) in images.iter().zip(&decoded).zip(&strides) {
            batches.push(patchify_decoded(
                buffer,
                PatchifyGeometry {
                    width: image.width,
                    height: image.height,
                    stride: *stride,
                    output_width: image.output_width,
                    output_height: image.output_height,
                },
                device,
                stream,
            )?);
        }
        Ok(batches)
    })();
    finish_cleanup(
        result,
        decoded
            .drain(..)
            .map(CudaDeviceBuffer::close)
            .collect::<Vec<_>>(),
    )
}

#[cfg(feature = "cuda")]
fn check(status: H200Status) -> Result<()> {
    if status == H200_OK {
        Ok(())
    } else {
        anyhow::bail!("H200 CUDA call failed with status {status}")
    }
}

#[cfg(feature = "cuda")]
fn convert_device_info(raw: &H200DeviceInfoRaw) -> DeviceInfo {
    let length = raw
        .name
        .iter()
        .position(|character| *character == 0)
        .unwrap_or(raw.name.len());
    let bytes = unsafe { std::slice::from_raw_parts(raw.name.as_ptr().cast::<u8>(), length) };
    DeviceInfo {
        name: String::from_utf8_lossy(bytes).into_owned(),
        compute_capability: (raw.compute_major, raw.compute_minor),
        total_memory_bytes: raw.total_memory_bytes,
        free_memory_bytes: raw.free_memory_bytes,
        sm_count: raw.sm_count,
        nvlink_peer: raw.nvlink_peer_access != 0,
        persisting_l2_max: raw.persisting_l2_max,
        green_ctx_sm_granularity: raw.green_ctx_sm_granularity,
        nvlink_peer_access: raw.nvlink_peer_access != 0,
        nvlink_multicast_capable: raw.nvlink_multicast_capable != 0,
        nvml_power_mw: (raw.nvml_power_valid != 0).then_some(raw.nvml_power_mw),
        jpeg_engine_count: raw.jpeg_engine_count,
        physical_l2_bytes: raw.physical_l2_bytes,
        access_policy_max_window_bytes: raw.access_policy_max_window_bytes,
        persisting_l2_limit_bytes: raw.persisting_l2_limit_bytes,
        access_policy_window_bytes: raw.access_policy_window_bytes,
    }
}

#[cfg(feature = "cuda")]
pub fn query_native_device_info(device: i32) -> Result<DeviceInfo> {
    let mut raw = H200DeviceInfoRaw::default();
    check(unsafe { h200_query_device_info(device, &mut raw) })?;
    Ok(convert_device_info(&raw))
}

#[cfg(feature = "cuda")]
pub fn query_native_nvlink_peer(device: i32, peer: i32) -> Result<bool> {
    let mut accessible = 0;
    check(unsafe { h200_query_nvlink_peer(device, peer, &mut accessible) })?;
    Ok(accessible != 0)
}

#[cfg(test)]
mod host_vision_tests {
    use super::decode_host_rgb_padded;
    use crate::contracts::ImageInput;
    use image::{ImageFormat, Rgb, RgbImage};
    use std::io::Cursor;
    use zeroize::Zeroizing;

    #[test]
    fn transparent_png_matches_white_compositing_before_resize() {
        let mut bytes = Cursor::new(Vec::new());
        let image = image::RgbaImage::from_fn(5, 1, |x, _| {
            image::Rgba([0, 10, 240, [0, 1, 128, 211, 255][x as usize]])
        });
        image.write_to(&mut bytes, ImageFormat::Png).unwrap();
        let input = ImageInput::from_png(Zeroizing::new(bytes.into_inner()), 0).unwrap();
        let (padded, _) = decode_host_rgb_padded(&input).unwrap();
        assert_eq!(
            &padded[..15],
            &[
                255, 255, 255, 254, 254, 255, 127, 132, 247, 44, 52, 243, 0, 10, 240
            ]
        );
    }

    #[test]
    fn host_png_decode_produces_exact_padded_rgb() {
        let mut png_bytes = Vec::new();
        let img = RgbImage::from_pixel(64, 64, Rgb([255, 0, 0]));
        img.write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)
            .unwrap();
        let input = ImageInput {
            source: "test.png".into(),
            digest: "00".repeat(32),
            mime: "image/png".into(),
            bytes: Zeroizing::new(png_bytes),
            width: 64,
            height: 64,
            output_width: 28,
            output_height: 28,
            embedding_count: 1,
            token_position: 0,
            needs_host_decode: true,
        };
        let (padded, stride) = decode_host_rgb_padded(&input).unwrap();
        assert_eq!(stride, 64 * 3 + 64);
        assert_eq!(padded.len(), stride as usize * 64);
        assert_eq!(&padded[0..3], &[255, 0, 0]);
        assert_eq!(
            &padded[stride as usize * 63..stride as usize * 63 + 3],
            &[255, 0, 0]
        );
        assert_eq!(&padded[64 * 3..stride as usize], &[0u8; 64]);
    }
}
