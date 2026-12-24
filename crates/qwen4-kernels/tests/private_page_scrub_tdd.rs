use std::path::Path;

const SYMBOL: &str = "kv_fp8_scrub_private_pages_sm120";

#[test]
fn blackwell_image_exports_private_page_scrub() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
    let source =
        std::fs::read_to_string(root.join("sm120/scrub.cuh")).expect("private page scrub kernel");
    assert!(source.contains(&format!("void {SYMBOL}(")));
    let image = std::fs::read_to_string(root.join("qwen4_sm120.cu")).unwrap();
    assert!(image.contains("#include \"sm120/scrub.cuh\""));
}

#[cfg(feature = "cuda")]
#[path = "common/standalone.rs"]
mod standalone;

#[cfg(feature = "cuda")]
mod gpu {
    use super::standalone::{cubin, dtod, measure};
    use super::*;
    use qwen4_kernels::CudaBackend;

    #[repr(C)]
    struct PrivateScrubPages {
        layers: [[u64; 4]; 10],
        pages: [u32; 256],
    }

    #[test]
    fn short_prefill_scatter_excludes_stale_descriptors_and_unused_rows() {
        const WIDTHS: [usize; 4] = [512, 512, 8, 8];
        let backend = CudaBackend::new(0).expect("cuda device 0");
        let module = backend
            .load_cubin_module(&cubin(&backend, "common"))
            .unwrap();
        let scatter = module
            .get_function("kv_fp8_scatter_gather_all_layers_sm120")
            .unwrap();
        let (lib, copy) = dtod();
        let stream = backend.raw_stream();
        let mut mapped = backend.alloc_pinned_mapped_bytes(128 * 1024).unwrap();
        let base = mapped.device_ptr();
        let mut planes = Vec::new();
        let mut ptrs = [0u64; 8];
        for (i, width) in WIDTHS.into_iter().enumerate() {
            let input: Vec<_> = (0..512 * width)
                .map(|n| ((n / width * 223 + n % width * 37 + i * 17) % 253) as u8)
                .collect();
            let mut src = backend.alloc_device_bytes_raw(input.len()).unwrap();
            let dst = backend.alloc_device_bytes_raw(1024 * width).unwrap();
            src.copy_from_host(&input).unwrap();
            ptrs[i] = src.device_ptr();
            ptrs[i + 4] = dst.device_ptr();
            planes.push((src, dst, input, width));
        }
        let layer = 9 * 64;
        let desc = 640 + 63 * 512;
        mapped.as_mut_slice()[layer..layer + 64].copy_from_slice(bytemuck::bytes_of(&ptrs));
        for rows in [512usize, 273, 17, 1] {
            let mut pages = [[0, 0, 16, 0]; 32];
            let count = rows.div_ceil(16);
            for (i, page) in pages[..count].iter_mut().enumerate() {
                *page = [
                    (i * 16) as u32,
                    ((2 * i + 1) * 16) as u32,
                    (rows - i * 16).min(16) as u32,
                    0,
                ];
            }
            mapped.as_mut_slice()[desc..desc + 512].copy_from_slice(bytemuck::bytes_of(&pages));
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            for (_, dst, _, width) in &mut planes {
                dst.copy_from_host(&vec![0xff; 1024 * *width]).unwrap();
            }
            let launch = || {
                let mut params: [u64; 9] = std::array::from_fn(|i| base + (layer + 8 * i) as u64);
                params[8] = base + desc as u64;
                let mut n = count as i32;
                let mut direction = 0i32;
                let mut args = [std::ptr::null_mut(); 11];
                for (arg, param) in args.iter_mut().zip(&mut params) {
                    *arg = std::ptr::from_mut(param).cast();
                }
                args[9] = std::ptr::from_mut(&mut n).cast();
                args[10] = std::ptr::from_mut(&mut direction).cast();
                unsafe {
                    scatter
                        .launch((count as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
                        .unwrap();
                }
            };
            let fused = measure(&backend, &launch);
            for (i, (_, dst, input, width)) in planes.iter().enumerate() {
                let mut expected = vec![0xff; 1024 * width];
                for r in 0..rows {
                    let target = ((r / 16 * 2 + 1) * 16 + r % 16) * width;
                    expected[target..target + width]
                        .copy_from_slice(&input[r * width..(r + 1) * width]);
                }
                let mut actual = vec![0; expected.len()];
                dst.copy_to_host(&mut actual).unwrap();
                assert!(actual == expected, "rows {rows}, plane {i}");
            }
            let prior = measure(&backend, &|| {
                for &[src, dst, len, _] in &pages[..count] {
                    for (i, width) in WIDTHS.into_iter().enumerate() {
                        let into = ptrs[i + 4] + dst as u64 * width as u64;
                        let from = ptrs[i] + src as u64 * width as u64;
                        assert_eq!(unsafe { copy(into, from, len as usize * width, stream) }, 0);
                    }
                }
            });
            eprintln!("short prefill rows={rows} dtod_us={prior:.3} scatter_us={fused:.3}");
        }
        unsafe { libc::dlclose(lib) };
    }

    #[test]
    fn scrub_every_private_kv_and_scale_byte_without_touching_adjacent_shared_pages() {
        const PHYSICAL_PAGES: usize = 515;
        const STRIDES: [usize; 4] = [8192, 8192, 128, 128];
        let backend = CudaBackend::new(0).expect("cuda device 0");
        let module = backend
            .load_cubin_module(&cubin(&backend, "scrub"))
            .unwrap();
        let kernel = module.get_function(SYMBOL).unwrap();
        let stream = backend.raw_stream();
        let mut layers = [[0u64; 4]; 10];
        let mut buffers = Vec::new();
        for layer in &mut layers {
            for (ptr, stride) in layer.iter_mut().zip(STRIDES) {
                let mut buf = backend
                    .alloc_device_bytes_raw(PHYSICAL_PAGES * stride)
                    .unwrap();
                let sentinel = (buffers.len() + 1) as u8;
                buf.copy_from_host(&vec![sentinel; PHYSICAL_PAGES * stride])
                    .unwrap();
                *ptr = buf.device_ptr();
                buffers.push((buf, stride, sentinel));
            }
        }
        let pages: Vec<_> = (0..257u32).rev().map(|p| 2 * p + 1).collect();
        let launch = |ids: &[u32]| {
            let mut plan = PrivateScrubPages {
                layers,
                pages: [0; 256],
            };
            for tile in ids.chunks(256) {
                plan.pages[..tile.len()].copy_from_slice(tile);
                let mut args = [std::ptr::from_mut(&mut plan).cast()];
                unsafe {
                    kernel
                        .launch(
                            (tile.len() as u32, 10, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut args,
                        )
                        .unwrap();
                }
            }
        };
        launch(&pages);
        backend.synchronize().unwrap();
        for (buf, stride, sentinel) in &buffers {
            let mut actual = vec![0u8; PHYSICAL_PAGES * stride];
            buf.copy_to_host(&mut actual).unwrap();
            for (id, row) in actual.chunks_exact(*stride).enumerate() {
                let expected = if id % 2 == 1 { 0 } else { *sentinel };
                assert!(
                    row.iter().all(|&v| v == expected),
                    "buffer {sentinel} page {id}"
                );
            }
        }
        for n in [1, 8, 64] {
            let ids = &pages[..n];
            let baseline = measure(&backend, &|| {
                for (buf, stride, _) in &buffers {
                    for &id in ids {
                        let ptr = buf.device_ptr() + id as u64 * *stride as u64;
                        unsafe { backend.memset_zero_raw_async(ptr, *stride, stream).unwrap() };
                    }
                }
            });
            let fused = measure(&backend, &|| launch(ids));
            eprintln!("scattered private pages={n} memset_us={baseline:.3} fused_us={fused:.3}");
        }
    }
}
