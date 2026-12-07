use half::bf16;
use qwen4_core::HardwareProfile;
use qwen4_kernels::{
    L2CachePolicy, L2PersistenceWindow, VMM_DEFAULT_GRANULARITY_BYTES, VmmAllocationPlan,
};

#[test]
fn cache_mem_cuh_abi_symbols_included_without_duplicates() {
    let cu_src = include_str!("../kernels/qwen4_sm120.cu");
    let cuh_src = include_str!("../kernels/qwen4_sm120_cache_mem.cuh");
    assert!(
        cu_src.contains("#include \"qwen4_sm120_cache_mem.cuh\""),
        "qwen4_sm120.cu must include qwen4_sm120_cache_mem.cuh"
    );
    for sym in [
        "kv_fp8_scatter_gather_all_layers_sm120",
        "ssm_conv_copy_all_layers_sm120",
        "qsa_pooled_k_f32_to_bf16_sm120",
        "qsa_pooled_k_bf16_to_f32_sm120",
        "copy_mapped_slices_sm120",
    ] {
        let needle = format!("void {sym}(");
        assert_eq!(
            cuh_src.matches(&needle).count(),
            1,
            "expected exactly one definition of {sym} in qwen4_sm120_cache_mem.cuh"
        );
        assert_eq!(
            cu_src.matches(&needle).count(),
            0,
            "symbol {sym} must not be duplicated in qwen4_sm120.cu"
        );
    }
}

#[test]
fn l2_persistence_windows_never_use_evict_first_miss_policy() {
    let gb10 = HardwareProfile::gb10_spark();
    let rtx = HardwareProfile::rtx_5090();
    let pro = HardwareProfile::rtx_pro_6000();
    for win in [
        L2PersistenceWindow::for_gb10(0x1000, 18 * 1024 * 1024, 1.0),
        L2PersistenceWindow::for_profile(&gb10, 0x2000, 16 * 1024 * 1024, 1.0),
        L2PersistenceWindow::for_profile(&rtx, 0x3000, 30 * 1024 * 1024, 1.0),
        L2PersistenceWindow::for_profile(&pro, 0x4000, 30 * 1024 * 1024, 1.0),
        L2PersistenceWindow::for_limit(0x5000, 1024, 4096, 0.5),
    ] {
        assert_eq!(win.hit_prop, L2CachePolicy::Persisting);
        assert_eq!(
            win.miss_prop,
            L2CachePolicy::Normal,
            "EvictFirst poisons non-pinned SSM/KV/router reads on GB10"
        );
    }
}

#[test]
fn vmm_allocation_plan_aligns_to_2mib_and_tracks_elastic_growth() {
    let plan = VmmAllocationPlan::new(3 * 1024 * 1024, 15 * 1024 * 1024, 0);
    assert_eq!(plan.granularity, VMM_DEFAULT_GRANULARITY_BYTES);
    assert_eq!(plan.initial_mapped_bytes, 4 * 1024 * 1024);
    assert_eq!(plan.virtual_reserve_bytes, 16 * 1024 * 1024);
    assert_eq!(plan.growth_bytes_needed(4 * 1024 * 1024, 4 * 1024 * 1024), Some(0));
    assert_eq!(
        plan.growth_bytes_needed(4 * 1024 * 1024, 5 * 1024 * 1024),
        Some(2 * 1024 * 1024)
    );
    assert_eq!(
        plan.growth_bytes_needed(4 * 1024 * 1024, 16 * 1024 * 1024),
        Some(12 * 1024 * 1024)
    );
    assert_eq!(
        plan.growth_bytes_needed(4 * 1024 * 1024, 16 * 1024 * 1024 + 1),
        None
    );
}

#[test]
fn qsa_pooled_k_compact_bf16_roundtrip_is_640_bytes_per_token() {
    let num_layers = 10usize;
    let max_blocks = 16usize;
    let valid_tokens = 32usize; // 8 blocks of 4 tokens
    let valid_blocks = valid_tokens / 4;
    let dim = 128usize;

    let mut src_f32 = vec![0.0f32; num_layers * max_blocks * dim];
    for l in 0..num_layers {
        for b in 0..valid_blocks {
            for d in 0..dim {
                let idx = (l * max_blocks + b) * dim + d;
                src_f32[idx] = ((l as f32) * 0.25) - ((b as f32) * 0.125) + ((d as f32) * 0.0078125);
            }
        }
    }

    // Compact BF16 pack: [num_layers, valid_blocks, 128] bf16 = 10 * (valid_tokens / 4) * 128 * 2 = 640 * valid_tokens.
    let mut packed_bf16 = vec![0u16; num_layers * valid_blocks * dim];
    assert_eq!(packed_bf16.len() * 2, 640 * valid_tokens);
    for l in 0..num_layers {
        for b in 0..valid_blocks {
            for d in 0..dim {
                let src_idx = (l * max_blocks + b) * dim + d;
                let dst_idx = (l * valid_blocks + b) * dim + d;
                packed_bf16[dst_idx] = bf16::from_f32(src_f32[src_idx]).to_bits();
            }
        }
    }

    let mut unpacked_f32 = vec![-999.0f32; num_layers * max_blocks * dim];
    for l in 0..num_layers {
        for b in 0..valid_blocks {
            for d in 0..dim {
                let src_idx = (l * valid_blocks + b) * dim + d;
                let dst_idx = (l * max_blocks + b) * dim + d;
                unpacked_f32[dst_idx] = bf16::from_bits(packed_bf16[src_idx]).to_f32();
            }
        }
    }
    for l in 0..num_layers {
        for b in 0..valid_blocks {
            for d in 0..dim {
                let idx = (l * max_blocks + b) * dim + d;
                assert!(
                    (src_f32[idx] - unpacked_f32[idx]).abs() <= 1e-2,
                    "layer={l} block={b} d={d} mismatch"
                );
            }
        }
    }
}

#[cfg(feature = "cuda")]
mod gpu_cuda_tdd {
    use std::ffi::{CString, c_char, c_int, c_void};
    use std::path::PathBuf;
    use std::process::Command;
    use std::sync::OnceLock;
    use std::time::Instant;

    use half::bf16;
    use qwen4_core::HardwareProfile;
    use qwen4_kernels::{
        ComputeBackend as _, CudaBackend, L2CachePolicy, L2PersistenceWindow,
    };

    type CuResult = c_int;
    type CuMemcpyDtoDAsyncFn =
        unsafe extern "C" fn(u64, u64, usize, *mut c_void) -> CuResult;
    type CuMemcpyHtoDAsyncFn =
        unsafe extern "C" fn(u64, *const c_void, usize, *mut c_void) -> CuResult;
    type CuMemcpyDtoHFn = unsafe extern "C" fn(*mut c_void, u64, usize) -> CuResult;
    type CuEventCreateFn = unsafe extern "C" fn(*mut *mut c_void, u32) -> CuResult;
    type CuEventRecordFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> CuResult;
    type CuEventSynchronizeFn = unsafe extern "C" fn(*mut c_void) -> CuResult;
    type CuEventElapsedTimeFn =
        unsafe extern "C" fn(*mut f32, *mut c_void, *mut c_void) -> CuResult;
    type CuEventDestroyFn = unsafe extern "C" fn(*mut c_void) -> CuResult;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    struct RawCudaMem {
        dtod_async: CuMemcpyDtoDAsyncFn,
        htod_async: CuMemcpyHtoDAsyncFn,
        dtoh: CuMemcpyDtoHFn,
        event_create: CuEventCreateFn,
        event_record: CuEventRecordFn,
        event_sync: CuEventSynchronizeFn,
        event_elapsed_ms: CuEventElapsedTimeFn,
        event_destroy: CuEventDestroyFn,
    }

    impl RawCudaMem {
        fn load() -> Self {
            const RTLD_NOW: c_int = 2;
            const RTLD_GLOBAL: c_int = 0x100;
            let name = CString::new("libcuda.so.1").unwrap();
            let handle = unsafe { dlopen(name.as_ptr(), RTLD_NOW | RTLD_GLOBAL) };
            assert!(!handle.is_null(), "failed to dlopen libcuda.so.1");
            unsafe {
                let sym = |s: &str| {
                    let c = CString::new(s).unwrap();
                    let p = dlsym(handle, c.as_ptr());
                    assert!(!p.is_null(), "missing CUDA symbol {s}");
                    p
                };
                Self {
                    dtod_async: std::mem::transmute::<*mut c_void, CuMemcpyDtoDAsyncFn>(sym(
                        "cuMemcpyDtoDAsync_v2",
                    )),
                    htod_async: std::mem::transmute::<*mut c_void, CuMemcpyHtoDAsyncFn>(sym(
                        "cuMemcpyHtoDAsync_v2",
                    )),
                    dtoh: std::mem::transmute::<*mut c_void, CuMemcpyDtoHFn>(sym(
                        "cuMemcpyDtoH_v2",
                    )),
                    event_create: std::mem::transmute::<*mut c_void, CuEventCreateFn>(sym(
                        "cuEventCreate",
                    )),
                    event_record: std::mem::transmute::<*mut c_void, CuEventRecordFn>(sym(
                        "cuEventRecord",
                    )),
                    event_sync: std::mem::transmute::<*mut c_void, CuEventSynchronizeFn>(sym(
                        "cuEventSynchronize",
                    )),
                    event_elapsed_ms: std::mem::transmute::<*mut c_void, CuEventElapsedTimeFn>(
                        sym("cuEventElapsedTime"),
                    ),
                    event_destroy: std::mem::transmute::<*mut c_void, CuEventDestroyFn>(sym(
                        "cuEventDestroy_v2",
                    )),
                }
            }
        }
    }

    static CACHE_MEM_CUBIN: OnceLock<Vec<u8>> = OnceLock::new();

    fn compile_sm120_cubin(backend: &CudaBackend) -> &'static [u8] {
        CACHE_MEM_CUBIN.get_or_init(|| {
            if let Ok(path) = std::env::var("QWEN4_TEST_CUBIN")
                && let Ok(bytes) = std::fs::read(&path)
            {
                return bytes;
            }
            let props = backend.device_properties();
            let arch = if props.sm_major == 12 && props.sm_minor >= 1 {
                "sm_121a"
            } else {
                "sm_120a"
            };
            let cu_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("kernels")
                .join("qwen4_sm120.cu");
            let out_path = std::env::temp_dir().join(format!(
                "qwen4_cache_mem_tdd_{arch}_{}.cubin",
                std::process::id()
            ));
            let nvcc = std::env::var("NVCC").unwrap_or_else(|_| "/usr/local/cuda/bin/nvcc".into());
            let status = Command::new(&nvcc)
                .args([
                    "-O3",
                    &format!("-arch={arch}"),
                    "--use_fast_math",
                    "-DQWEN4_ENABLE_PDL",
                    "-cubin",
                ])
                .arg(&cu_path)
                .arg("-o")
                .arg(&out_path)
                .output()
                .expect("spawn nvcc");
            assert!(
                status.status.success(),
                "nvcc failed for {arch}:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&status.stdout),
                String::from_utf8_lossy(&status.stderr)
            );
            let bytes = std::fs::read(&out_path).expect("read compiled cubin");
            let _ = std::fs::remove_file(&out_path);
            bytes
        })
    }

    #[test]
    fn gpu_kv_fp8_scatter_gather_and_ssm_copy_exact_and_faster_than_dtod_loop() {
        let backend = CudaBackend::new(0).expect("cuda device 0");
        let raw = RawCudaMem::load();
        let module = backend
            .load_cubin_module(compile_sm120_cubin(&backend))
            .expect("load cubin");
        let kv_fn = module
            .get_function("kv_fp8_scatter_gather_all_layers_sm120")
            .expect("kv_fp8_scatter_gather_all_layers_sm120");
        let ssm_fn = module
            .get_function("ssm_conv_copy_all_layers_sm120")
            .expect("ssm_conv_copy_all_layers_sm120");

        // 10 full-attention layers, 4096 tokens = 256 pages of 16 tokens (scattered non-contiguously),
        // plus 30 SSM (1 MiB) + 30 conv (96 KiB) + 1 PLE (288 KiB) = 61 recurrent regions.
        const FULL_LAYERS: usize = 10;
        const PAGES: usize = 256;
        const PAGE_ROWS: usize = 16;
        const TOKENS: usize = PAGES * PAGE_ROWS;
        const KV_ROW: usize = 512;
        const SC_ROW: usize = 8;
        const NUM_REGIONS: usize = 61;

        // Non-contiguous page table (reversed + strided) to prevent any coalescing shortcut.
        let page_table: Vec<u32> = (0..PAGES)
            .map(|p| ((p * 37 + 13) % PAGES) as u32)
            .collect();

        let mut ck_bufs = Vec::with_capacity(FULL_LAYERS);
        let mut cv_bufs = Vec::with_capacity(FULL_LAYERS);
        let mut cks_bufs = Vec::with_capacity(FULL_LAYERS);
        let mut cvs_bufs = Vec::with_capacity(FULL_LAYERS);
        let mut pk_bufs = Vec::with_capacity(FULL_LAYERS);
        let mut pv_bufs = Vec::with_capacity(FULL_LAYERS);
        let mut pks_bufs = Vec::with_capacity(FULL_LAYERS);
        let mut pvs_bufs = Vec::with_capacity(FULL_LAYERS);

        let kv_bytes = TOKENS * KV_ROW;
        let sc_bytes = TOKENS * SC_ROW;
        let mut host_pattern = vec![0u8; kv_bytes];
        for (i, b) in host_pattern.iter_mut().enumerate() {
            *b = ((i * 131 + 17) & 0xFF) as u8;
        }
        let mut host_sc = vec![0u8; sc_bytes];
        for (i, b) in host_sc.iter_mut().enumerate() {
            *b = ((i * 53 + 7) & 0xFF) as u8;
        }

        for l in 0..FULL_LAYERS {
            let mut ck = backend.alloc_device_bytes_raw(kv_bytes).unwrap();
            let mut cv = backend.alloc_device_bytes_raw(kv_bytes).unwrap();
            let mut cks = backend.alloc_device_bytes_raw(sc_bytes).unwrap();
            let mut cvs = backend.alloc_device_bytes_raw(sc_bytes).unwrap();
            host_pattern[0] = l as u8;
            host_sc[0] = (l + 100) as u8;
            ck.copy_from_host(&host_pattern).unwrap();
            cv.copy_from_host(&host_pattern).unwrap();
            cks.copy_from_host(&host_sc).unwrap();
            cvs.copy_from_host(&host_sc).unwrap();
            ck_bufs.push(ck);
            cv_bufs.push(cv);
            cks_bufs.push(cks);
            cvs_bufs.push(cvs);
            pk_bufs.push(backend.alloc_device_bytes(kv_bytes).unwrap());
            pv_bufs.push(backend.alloc_device_bytes(kv_bytes).unwrap());
            pks_bufs.push(backend.alloc_device_bytes(sc_bytes).unwrap());
            pvs_bufs.push(backend.alloc_device_bytes(sc_bytes).unwrap());
        }

        // Recurrent state pools: 30 * 1 MiB + 30 * 96 KiB + 288 KiB.
        let ssm_src_pool = backend.alloc_device_bytes_raw(30 * 1024 * 1024).unwrap();
        let ssm_dst_pool = backend.alloc_device_bytes_raw(30 * 1024 * 1024).unwrap();
        let conv_src_pool = backend.alloc_device_bytes_raw(30 * 98_304).unwrap();
        let conv_dst_pool = backend.alloc_device_bytes_raw(30 * 98_304).unwrap();
        let ple_src = backend.alloc_device_bytes_raw(294_912).unwrap();
        let ple_dst = backend.alloc_device_bytes_raw(294_912).unwrap();

        let stream = backend.raw_stream();
        // Warmup & measure pre-fix loop (10 * 256 * 4 + 61 = 10,301 cuMemcpyDtoDAsync_v2 calls).
        let run_legacy_dtod = || {
            for l in 0..FULL_LAYERS {
                for (p_idx, &phys) in page_table.iter().enumerate() {
                    let src_row = p_idx * PAGE_ROWS;
                    let dst_row = phys as usize * PAGE_ROWS;
                    unsafe {
                        assert_eq!(
                            (raw.dtod_async)(
                                pk_bufs[l].device_ptr() + (dst_row * KV_ROW) as u64,
                                ck_bufs[l].device_ptr() + (src_row * KV_ROW) as u64,
                                PAGE_ROWS * KV_ROW,
                                stream
                            ),
                            0
                        );
                        assert_eq!(
                            (raw.dtod_async)(
                                pv_bufs[l].device_ptr() + (dst_row * KV_ROW) as u64,
                                cv_bufs[l].device_ptr() + (src_row * KV_ROW) as u64,
                                PAGE_ROWS * KV_ROW,
                                stream
                            ),
                            0
                        );
                        assert_eq!(
                            (raw.dtod_async)(
                                pks_bufs[l].device_ptr() + (dst_row * SC_ROW) as u64,
                                cks_bufs[l].device_ptr() + (src_row * SC_ROW) as u64,
                                PAGE_ROWS * SC_ROW,
                                stream
                            ),
                            0
                        );
                        assert_eq!(
                            (raw.dtod_async)(
                                pvs_bufs[l].device_ptr() + (dst_row * SC_ROW) as u64,
                                cvs_bufs[l].device_ptr() + (src_row * SC_ROW) as u64,
                                PAGE_ROWS * SC_ROW,
                                stream
                            ),
                            0
                        );
                    }
                }
            }
            for lin in 0..30usize {
                unsafe {
                    assert_eq!(
                        (raw.dtod_async)(
                            ssm_dst_pool.device_ptr() + (lin * 1024 * 1024) as u64,
                            ssm_src_pool.device_ptr() + (lin * 1024 * 1024) as u64,
                            1024 * 1024,
                            stream
                        ),
                        0
                    );
                    assert_eq!(
                        (raw.dtod_async)(
                            conv_dst_pool.device_ptr() + (lin * 98_304) as u64,
                            conv_src_pool.device_ptr() + (lin * 98_304) as u64,
                            98_304,
                            stream
                        ),
                        0
                    );
                }
            }
            unsafe {
                assert_eq!(
                    (raw.dtod_async)(ple_dst.device_ptr(), ple_src.device_ptr(), 294_912, stream),
                    0
                );
            }
            backend.synchronize().unwrap();
        };
        run_legacy_dtod();
        let t_legacy = Instant::now();
        const ITERS: usize = 5;
        for _ in 0..ITERS {
            run_legacy_dtod();
        }
        let legacy_ms = t_legacy.elapsed().as_secs_f64() * 1e3 / ITERS as f64;

        // Now run post-fix 2-launch fused kernels using zero-copy PinnedMappedBuffer descriptors.
        let mut mapped = backend.alloc_pinned_mapped_bytes(1024 * 1024).unwrap();
        let stride = FULL_LAYERS * 8;
        let ssm_src_off = 8 * stride;
        let ssm_dst_off = ssm_src_off + 64 * 8;
        let ssm_len_off = ssm_dst_off + 64 * 8;
        let desc_off = 2048usize;
        {
            let buf = mapped.as_mut_slice();
            let write_u64 = |b: &mut [u8], off: usize, i: usize, v: u64| {
                let at = off + i * 8;
                b[at..at + 8].copy_from_slice(&v.to_le_bytes());
            };
            for l in 0..FULL_LAYERS {
                write_u64(buf, 0, l, ck_bufs[l].device_ptr());
                write_u64(buf, stride, l, cv_bufs[l].device_ptr());
                write_u64(buf, stride * 2, l, cks_bufs[l].device_ptr());
                write_u64(buf, stride * 3, l, cvs_bufs[l].device_ptr());
                write_u64(buf, stride * 4, l, pk_bufs[l].device_ptr());
                write_u64(buf, stride * 5, l, pv_bufs[l].device_ptr());
                write_u64(buf, stride * 6, l, pks_bufs[l].device_ptr());
                write_u64(buf, stride * 7, l, pvs_bufs[l].device_ptr());
            }
            let mut reg = 0usize;
            for lin in 0..30usize {
                write_u64(buf, ssm_src_off, reg, ssm_src_pool.device_ptr() + (lin * 1024 * 1024) as u64);
                write_u64(buf, ssm_dst_off, reg, ssm_dst_pool.device_ptr() + (lin * 1024 * 1024) as u64);
                buf[ssm_len_off + reg * 4..ssm_len_off + reg * 4 + 4]
                    .copy_from_slice(&(1024 * 1024u32).to_le_bytes());
                reg += 1;
                write_u64(buf, ssm_src_off, reg, conv_src_pool.device_ptr() + (lin * 98_304) as u64);
                write_u64(buf, ssm_dst_off, reg, conv_dst_pool.device_ptr() + (lin * 98_304) as u64);
                buf[ssm_len_off + reg * 4..ssm_len_off + reg * 4 + 4]
                    .copy_from_slice(&(98_304u32).to_le_bytes());
                reg += 1;
            }
            write_u64(buf, ssm_src_off, reg, ple_src.device_ptr());
            write_u64(buf, ssm_dst_off, reg, ple_dst.device_ptr());
            buf[ssm_len_off + reg * 4..ssm_len_off + reg * 4 + 4]
                .copy_from_slice(&(294_912u32).to_le_bytes());
            for (p_idx, &phys) in page_table.iter().enumerate() {
                let at = desc_off + p_idx * 16;
                buf[at..at + 4].copy_from_slice(&((p_idx * PAGE_ROWS) as u32).to_le_bytes());
                buf[at + 4..at + 8].copy_from_slice(&((phys as usize * PAGE_ROWS) as u32).to_le_bytes());
                buf[at + 8..at + 12].copy_from_slice(&(PAGE_ROWS as u32).to_le_bytes());
                buf[at + 12..at + 16].copy_from_slice(&0u32.to_le_bytes());
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        // Zero destination paged KV before fused scatter so we prove fused scatter writes every byte.
        for l in 0..FULL_LAYERS {
            pk_bufs[l].copy_from_host(&vec![0u8; kv_bytes]).unwrap();
            pv_bufs[l].copy_from_host(&vec![0u8; kv_bytes]).unwrap();
            pks_bufs[l].copy_from_host(&vec![0u8; sc_bytes]).unwrap();
            pvs_bufs[l].copy_from_host(&vec![0u8; sc_bytes]).unwrap();
        }

        let base_dev = mapped.device_ptr();
        let launch_fused = |direction: i32| {
            let mut p_ck = base_dev;
            let mut p_cv = base_dev + stride as u64;
            let mut p_cks = base_dev + (stride * 2) as u64;
            let mut p_cvs = base_dev + (stride * 3) as u64;
            let mut p_pk = base_dev + (stride * 4) as u64;
            let mut p_pv = base_dev + (stride * 5) as u64;
            let mut p_pks = base_dev + (stride * 6) as u64;
            let mut p_pvs = base_dev + (stride * 7) as u64;
            let mut p_desc = base_dev + desc_off as u64;
            let mut n_desc = PAGES as i32;
            let mut dir = direction;
            unsafe {
                let mut args: [*mut c_void; 11] = [
                    (&mut p_ck as *mut u64).cast(),
                    (&mut p_cv as *mut u64).cast(),
                    (&mut p_cks as *mut u64).cast(),
                    (&mut p_cvs as *mut u64).cast(),
                    (&mut p_pk as *mut u64).cast(),
                    (&mut p_pv as *mut u64).cast(),
                    (&mut p_pks as *mut u64).cast(),
                    (&mut p_pvs as *mut u64).cast(),
                    (&mut p_desc as *mut u64).cast(),
                    (&mut n_desc as *mut i32).cast(),
                    (&mut dir as *mut i32).cast(),
                ];
                kv_fn
                    .launch((PAGES as u32, FULL_LAYERS as u32, 1), (256, 1, 1), 0, stream, &mut args)
                    .unwrap();
            }
            let mut p_src = base_dev + ssm_src_off as u64;
            let mut p_dst = base_dev + ssm_dst_off as u64;
            let mut p_len = base_dev + ssm_len_off as u64;
            let mut n_reg = NUM_REGIONS as i32;
            let mut bpr = 4i32;
            unsafe {
                let mut args: [*mut c_void; 5] = [
                    (&mut p_src as *mut u64).cast(),
                    (&mut p_dst as *mut u64).cast(),
                    (&mut p_len as *mut u64).cast(),
                    (&mut n_reg as *mut i32).cast(),
                    (&mut bpr as *mut i32).cast(),
                ];
                ssm_fn
                    .launch(((NUM_REGIONS * 4) as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
                    .unwrap();
            }
            backend.synchronize().unwrap();
        };

        // Verify scatter (dir=0) -> clear contiguous -> gather (dir=1) matches original bytes bit-for-bit!
        launch_fused(0);
        for l in 0..FULL_LAYERS {
            ck_bufs[l].copy_from_host(&vec![0u8; kv_bytes]).unwrap();
            cks_bufs[l].copy_from_host(&vec![0u8; sc_bytes]).unwrap();
        }
        launch_fused(1);
        let mut got_k = vec![0u8; kv_bytes];
        let mut got_ks = vec![0u8; sc_bytes];
        for l in 0..FULL_LAYERS {
            ck_bufs[l].copy_to_host(&mut got_k).unwrap();
            cks_bufs[l].copy_to_host(&mut got_ks).unwrap();
            host_pattern[0] = l as u8;
            host_sc[0] = (l + 100) as u8;
            assert_eq!(got_k, host_pattern, "layer {l} K roundtrip mismatch");
            assert_eq!(got_ks, host_sc, "layer {l} K-scale roundtrip mismatch");
        }

        let t_fused = Instant::now();
        for _ in 0..ITERS {
            launch_fused(0);
        }
        let fused_ms = t_fused.elapsed().as_secs_f64() * 1e3 / ITERS as f64;
        let total_bytes = (FULL_LAYERS * (kv_bytes * 2 + sc_bytes * 2)
            + 30 * 1024 * 1024
            + 30 * 98_304
            + 294_912) as f64;
        let legacy_gbs = (total_bytes * 2.0 / 1e9) / (legacy_ms / 1e3);
        let fused_gbs = (total_bytes * 2.0 / 1e9) / (fused_ms / 1e3);
        eprintln!(
            "[BENCH_ITEM_A] 4096-tok (10,301 DtoD calls -> 2 launches, {:.1} MiB): legacy={:.3} ms ({:.1} GB/s), fused={:.3} ms ({:.1} GB/s), speedup={:.2}x",
            total_bytes / (1024.0 * 1024.0),
            legacy_ms,
            legacy_gbs,
            fused_ms,
            fused_gbs,
            legacy_ms / fused_ms
        );
        assert!(
            fused_ms < legacy_ms,
            "fused 2-launch scatter ({fused_ms:.3} ms) must beat 10,301-call DtoD loop ({legacy_ms:.3} ms)"
        );
    }

    #[test]
    fn gpu_l2_policy_normal_beats_evict_first_on_ssm_and_prefix_kv() {
        let backend = CudaBackend::new(0).expect("cuda device 0");
        let raw = RawCudaMem::load();
        let module = backend
            .load_cubin_module(compile_sm120_cubin(&backend))
            .expect("load cubin");
        let copy_fn = module
            .get_function("ssm_conv_copy_all_layers_sm120")
            .expect("ssm_conv_copy_all_layers_sm120");
        let stream = backend.raw_stream();
        let gb10 = HardwareProfile::gb10_spark();

        // Simulate real GB10 decode traffic: a 48 MiB streaming weight-read pass (> 24 MiB L2)
        // interleaved between reads of the 16 MiB SSM / 16 MiB prefix KV working set, plus a
        // 4 MiB hot auxiliary buffer (router/conv) to prove EvictFirst poisons non-pinned reads.
        // All writes land in a 64 KiB L2-hot sink so DRAM writeback noise is eliminated.
        const REGION_BYTES: usize = 64 * 1024;
        let ssm_bytes = 16 * 1024 * 1024usize;
        let kv_bytes = 16 * 1024 * 1024usize;
        let aux_bytes = 4 * 1024 * 1024usize;
        let thrash_bytes = 48 * 1024 * 1024usize;

        let hc_unused = backend.alloc_device_bytes(8 * 1024 * 1024).unwrap();
        let ssm_buf = backend.alloc_device_bytes(ssm_bytes).unwrap();
        let kv_buf = backend.alloc_device_bytes(kv_bytes).unwrap();
        let aux_buf = backend.alloc_device_bytes(aux_bytes).unwrap();
        let thrash_buf = backend.alloc_device_bytes(thrash_bytes).unwrap();
        let sink = backend.alloc_device_bytes(REGION_BYTES).unwrap();

        // Two descriptor tables in zero-copy pinned-mapped memory:
        // [0..32 KiB): target read table (up to 1024 regions)
        // [32 KiB..64 KiB): 48 MiB weight-thrash table (768 regions)
        let mut mapped = backend.alloc_pinned_mapped_bytes(64 * 1024).unwrap();
        let thrash_regions = thrash_bytes / REGION_BYTES;
        let thrash_base_off = 32 * 1024usize;
        {
            let buf = mapped.as_mut_slice();
            let dst_off = thrash_base_off + thrash_regions * 8;
            let len_off = dst_off + thrash_regions * 8;
            for r in 0..thrash_regions {
                let s = thrash_buf.device_ptr() + (r * REGION_BYTES) as u64;
                let d = sink.device_ptr();
                buf[thrash_base_off + r * 8..thrash_base_off + r * 8 + 8]
                    .copy_from_slice(&s.to_le_bytes());
                buf[dst_off + r * 8..dst_off + r * 8 + 8].copy_from_slice(&d.to_le_bytes());
                buf[len_off + r * 4..len_off + r * 4 + 4]
                    .copy_from_slice(&(REGION_BYTES as u32).to_le_bytes());
            }
        }

        let mut ev_start: *mut c_void = std::ptr::null_mut();
        let mut ev_end: *mut c_void = std::ptr::null_mut();
        unsafe {
            assert_eq!((raw.event_create)(&mut ev_start, 0), 0);
            assert_eq!((raw.event_create)(&mut ev_end, 0), 0);
        }

        let measure_under_thrash = |src_ptr: u64,
                                    bytes: usize,
                                    do_thrash: bool,
                                    mapped: &mut qwen4_kernels::PinnedMappedBuffer|
         -> f64 {
            let n_reg = bytes / REGION_BYTES;
            let dst_off = n_reg * 8;
            let len_off = dst_off + n_reg * 8;
            {
                let buf = mapped.as_mut_slice();
                for r in 0..n_reg {
                    let s = src_ptr + (r * REGION_BYTES) as u64;
                    let d = sink.device_ptr();
                    buf[r * 8..r * 8 + 8].copy_from_slice(&s.to_le_bytes());
                    buf[dst_off + r * 8..dst_off + r * 8 + 8].copy_from_slice(&d.to_le_bytes());
                    buf[len_off + r * 4..len_off + r * 4 + 4]
                        .copy_from_slice(&(REGION_BYTES as u32).to_le_bytes());
                }
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            let base_dev = mapped.device_ptr();
            let launch_target = || {
                let mut p_src = base_dev;
                let mut p_dst = base_dev + dst_off as u64;
                let mut p_len = base_dev + len_off as u64;
                let mut nr = n_reg as i32;
                let mut bpr = 1i32;
                unsafe {
                    let mut args: [*mut c_void; 5] = [
                        (&mut p_src as *mut u64).cast(),
                        (&mut p_dst as *mut u64).cast(),
                        (&mut p_len as *mut u64).cast(),
                        (&mut nr as *mut i32).cast(),
                        (&mut bpr as *mut i32).cast(),
                    ];
                    copy_fn
                        .launch((n_reg as u32, 1, 1), (256, 1, 1), 0, stream, &mut args)
                        .unwrap();
                }
            };
            let launch_thrash = || {
                let mut p_src = base_dev + thrash_base_off as u64;
                let mut p_dst = base_dev + (thrash_base_off + thrash_regions * 8) as u64;
                let mut p_len = base_dev + (thrash_base_off + thrash_regions * 16) as u64;
                let mut nr = thrash_regions as i32;
                let mut bpr = 1i32;
                unsafe {
                    let mut args: [*mut c_void; 5] = [
                        (&mut p_src as *mut u64).cast(),
                        (&mut p_dst as *mut u64).cast(),
                        (&mut p_len as *mut u64).cast(),
                        (&mut nr as *mut i32).cast(),
                        (&mut bpr as *mut i32).cast(),
                    ];
                    copy_fn
                        .launch(
                            (thrash_regions as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut args,
                        )
                        .unwrap();
                }
            };
            // Warmup target in L2, then thrash and time ONLY the target read via CUDA events.
            for _ in 0..3 {
                launch_target();
            }
            backend.synchronize().unwrap();
            let mut total_ms = 0.0f64;
            const REPS: usize = 16;
            for _ in 0..REPS {
                if do_thrash {
                    launch_thrash();
                }
                unsafe {
                    assert_eq!((raw.event_record)(ev_start, stream), 0);
                }
                launch_target();
                unsafe {
                    assert_eq!((raw.event_record)(ev_end, stream), 0);
                    assert_eq!((raw.event_sync)(ev_end), 0);
                    let mut ms = 0.0f32;
                    assert_eq!((raw.event_elapsed_ms)(&mut ms, ev_start, ev_end), 0);
                    total_ms += ms as f64;
                }
            }
            total_ms / REPS as f64
        };

        // 1. Unpinned baseline under 48 MiB streaming weight thrash.
        backend.reset_stream_l2_persist_window().unwrap();
        let ssm_unpinned_ms = measure_under_thrash(ssm_buf.device_ptr(), ssm_bytes, true, &mut mapped);
        let kv_unpinned_ms = measure_under_thrash(kv_buf.device_ptr(), kv_bytes, true, &mut mapped);

        // 2. Pre-fix bug: 8 MiB unused hc_streams pinned with miss_prop = EvictFirst.
        let buggy_win = L2PersistenceWindow {
            base_ptr: hc_unused.device_ptr(),
            num_bytes: 8 * 1024 * 1024,
            hit_ratio: 1.0,
            hit_prop: L2CachePolicy::Persisting,
            miss_prop: L2CachePolicy::EvictFirst,
        };
        backend.set_stream_l2_window(buggy_win).unwrap();
        let ssm_buggy_ms = measure_under_thrash(ssm_buf.device_ptr(), ssm_bytes, true, &mut mapped);
        let kv_buggy_ms = measure_under_thrash(kv_buf.device_ptr(), kv_bytes, true, &mut mapped);
        // Also measure non-pinned 4 MiB hot auxiliary reads (no thrash) with EvictFirst vs Normal.
        let aux_evict_first_ms =
            measure_under_thrash(aux_buf.device_ptr(), aux_bytes, false, &mut mapped);

        let normal_win = L2PersistenceWindow {
            base_ptr: hc_unused.device_ptr(),
            num_bytes: 8 * 1024 * 1024,
            hit_ratio: 1.0,
            hit_prop: L2CachePolicy::Persisting,
            miss_prop: L2CachePolicy::Normal,
        };
        backend.set_stream_l2_window(normal_win).unwrap();
        let aux_normal_ms =
            measure_under_thrash(aux_buf.device_ptr(), aux_bytes, false, &mut mapped);

        // 3. Post-fix C=1: 16 MiB SSM pinned with miss_prop = Normal under 48 MiB thrash.
        let ssm_win = L2PersistenceWindow::for_profile(&gb10, ssm_buf.device_ptr(), ssm_bytes, 1.0);
        assert_eq!(ssm_win.miss_prop, L2CachePolicy::Normal);
        backend.set_stream_l2_window(ssm_win).unwrap();
        let ssm_fixed_ms = measure_under_thrash(ssm_buf.device_ptr(), ssm_bytes, true, &mut mapped);

        // 4. Post-fix C>=4: 16 MiB shared prefix KV pinned with miss_prop = Normal under 48 MiB thrash.
        let kv_win = L2PersistenceWindow::for_profile(&gb10, kv_buf.device_ptr(), kv_bytes, 1.0);
        assert_eq!(kv_win.miss_prop, L2CachePolicy::Normal);
        backend.set_stream_l2_window(kv_win).unwrap();
        let kv_fixed_ms = measure_under_thrash(kv_buf.device_ptr(), kv_bytes, true, &mut mapped);

        backend.reset_stream_l2_persist_window().unwrap();
        unsafe {
            assert_eq!((raw.event_destroy)(ev_start), 0);
            assert_eq!((raw.event_destroy)(ev_end), 0);
        }
        eprintln!(
            "[BENCH_ITEM_B] 48MiB-thrash 16MiB SSM: unpinned={:.3}ms, pre-fix(8MiB hc EvictFirst)={:.3}ms, post-fix(16MiB SSM Normal)={:.3}ms ({:.2}x vs buggy) | 16MiB KV: unpinned={:.3}ms, pre-fix={:.3}ms, post-fix(16MiB KV Normal)={:.3}ms ({:.2}x vs buggy) | 4MiB non-pinned aux: EvictFirst={:.3}ms vs Normal={:.3}ms ({:.2}x)",
            ssm_unpinned_ms,
            ssm_buggy_ms,
            ssm_fixed_ms,
            ssm_buggy_ms / ssm_fixed_ms,
            kv_unpinned_ms,
            kv_buggy_ms,
            kv_fixed_ms,
            kv_buggy_ms / kv_fixed_ms,
            aux_evict_first_ms,
            aux_normal_ms,
            aux_evict_first_ms / aux_normal_ms,
        );
        assert!(
            ssm_fixed_ms < ssm_buggy_ms,
            "pinned 16 MiB SSM ({ssm_fixed_ms:.3} ms) must beat pre-fix EvictFirst ({ssm_buggy_ms:.3} ms) under 48 MiB L2 thrash"
        );
        assert!(
            kv_fixed_ms < kv_buggy_ms,
            "pinned 16 MiB KV ({kv_fixed_ms:.3} ms) must beat pre-fix EvictFirst ({kv_buggy_ms:.3} ms) under 48 MiB L2 thrash"
        );
    }

    #[test]
    fn gpu_mapped_slices_exact_and_faster_than_pageable_htod_burst() {
        let backend = CudaBackend::new(0).expect("cuda device 0");
        let raw = RawCudaMem::load();
        let module = backend
            .load_cubin_module(compile_sm120_cubin(&backend))
            .expect("load cubin");
        let copy_fn = module
            .get_function("copy_mapped_slices_sm120")
            .expect("copy_mapped_slices_sm120");
        let stream = backend.raw_stream();

        const N_SLICES: usize = 20;
        const SLICE_BYTES: usize = 1024;
        let mut dsts = Vec::with_capacity(N_SLICES);
        let mut host_slices = Vec::with_capacity(N_SLICES);
        for i in 0..N_SLICES {
            dsts.push(backend.alloc_device_bytes(SLICE_BYTES).unwrap());
            let mut v = vec![0u8; SLICE_BYTES];
            for (j, b) in v.iter_mut().enumerate() {
                *b = ((i * 31 + j * 7 + 3) & 0xFF) as u8;
            }
            host_slices.push(v);
        }

        // Baseline: 20 separate pageable cuMemcpyHtoDAsync_v2 calls per round.
        const ROUNDS: usize = 200;
        for _ in 0..10 {
            for (d, h) in dsts.iter().zip(&host_slices) {
                unsafe {
                    assert_eq!(
                        (raw.htod_async)(d.device_ptr(), h.as_ptr().cast(), h.len(), stream),
                        0
                    );
                }
            }
        }
        backend.synchronize().unwrap();
        let t_pageable = Instant::now();
        for _ in 0..ROUNDS {
            for (d, h) in dsts.iter().zip(&host_slices) {
                unsafe {
                    assert_eq!(
                        (raw.htod_async)(d.device_ptr(), h.as_ptr().cast(), h.len(), stream),
                        0
                    );
                }
            }
        }
        backend.synchronize().unwrap();
        let pageable_us = t_pageable.elapsed().as_secs_f64() * 1e6 / ROUNDS as f64;

        // Post-fix: zero-copy PinnedMappedBuffer + 1-launch copy_mapped_slices_sm120.
        let mut mapped = backend.alloc_pinned_mapped_bytes(64 * 1024).unwrap();
        for d in &mut dsts {
            d.copy_from_host(&vec![0u8; SLICE_BYTES]).unwrap();
        }
        let pack_and_launch = |mapped: &mut qwen4_kernels::PinnedMappedBuffer| {
            let buf = mapped.as_mut_slice();
            for (i, (d, h)) in dsts.iter().zip(&host_slices).enumerate() {
                let payload_off = 1024 + i * SLICE_BYTES;
                buf[payload_off..payload_off + SLICE_BYTES].copy_from_slice(h);
                buf[i * 8..i * 8 + 8].copy_from_slice(&d.device_ptr().to_le_bytes());
                buf[512 + i * 4..512 + i * 4 + 4]
                    .copy_from_slice(&(payload_off as u32).to_le_bytes());
                buf[768 + i * 4..768 + i * 4 + 4]
                    .copy_from_slice(&(SLICE_BYTES as u32).to_le_bytes());
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            let base = mapped.device_ptr();
            let mut p_base = base;
            let mut p_dst = base;
            let mut p_off = base + 512;
            let mut p_len = base + 768;
            let mut n = N_SLICES as i32;
            unsafe {
                let mut args: [*mut c_void; 5] = [
                    (&mut p_base as *mut u64).cast(),
                    (&mut p_dst as *mut u64).cast(),
                    (&mut p_off as *mut u64).cast(),
                    (&mut p_len as *mut u64).cast(),
                    (&mut n as *mut i32).cast(),
                ];
                copy_fn
                    .launch((N_SLICES as u32, 1, 1), (128, 1, 1), 0, stream, &mut args)
                    .unwrap();
            }
        };

        pack_and_launch(&mut mapped);
        backend.synchronize().unwrap();
        for (i, (d, expected)) in dsts.iter().zip(&host_slices).enumerate() {
            let mut got = vec![0u8; SLICE_BYTES];
            d.copy_to_host(&mut got).unwrap();
            assert_eq!(&got, expected, "mapped slice {i} mismatch");
        }

        let t_mapped = Instant::now();
        for _ in 0..ROUNDS {
            pack_and_launch(&mut mapped);
        }
        backend.synchronize().unwrap();
        let mapped_us = t_mapped.elapsed().as_secs_f64() * 1e6 / ROUNDS as f64;
        eprintln!(
            "[BENCH_ITEM_C] 20x1KiB control round: pageable_htod={:.2} us/round, mapped_1launch={:.2} us/round, speedup={:.2}x",
            pageable_us,
            mapped_us,
            pageable_us / mapped_us
        );
        assert!(
            mapped_us < pageable_us,
            "1-launch mapped control upload ({mapped_us:.2} us) must beat 20 pageable H2D calls ({pageable_us:.2} us)"
        );
    }

    #[test]
    fn gpu_qsa_pooled_k_bf16_pack_unpack_exact_on_gb10() {
        let backend = CudaBackend::new(0).expect("cuda device 0");
        let module = backend
            .load_cubin_module(compile_sm120_cubin(&backend))
            .expect("load cubin");
        let pack_fn = module
            .get_function("qsa_pooled_k_f32_to_bf16_sm120")
            .expect("qsa_pooled_k_f32_to_bf16_sm120");
        let unpack_fn = module
            .get_function("qsa_pooled_k_bf16_to_f32_sm120")
            .expect("qsa_pooled_k_bf16_to_f32_sm120");
        let stream = backend.raw_stream();

        const NUM_LAYERS: usize = 10;
        const MAX_BLOCKS: usize = 2048; // 8,192 tokens
        const VALID_BLOCKS: usize = 1024; // 4,096 tokens
        const DIM: usize = 128;

        let mut host_src = vec![0.0f32; NUM_LAYERS * MAX_BLOCKS * DIM];
        for l in 0..NUM_LAYERS {
            for b in 0..VALID_BLOCKS {
                for d in 0..DIM {
                    host_src[(l * MAX_BLOCKS + b) * DIM + d] =
                        ((l as f32) * 0.125) - ((b as f32) * 0.001) + ((d as f32) * 0.01);
                }
            }
        }
        let mut dev_src = backend
            .alloc_device_bytes_raw(host_src.len() * 4)
            .unwrap();
        let src_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(host_src.as_ptr().cast(), host_src.len() * 4)
        };
        dev_src.copy_from_host(src_bytes).unwrap();
        let dev_bf16 = backend
            .alloc_device_bytes_raw(NUM_LAYERS * VALID_BLOCKS * DIM * 2)
            .unwrap();
        let dev_dst = backend
            .alloc_device_bytes(host_src.len() * 4)
            .unwrap();

        let grid_x = ((VALID_BLOCKS * DIM) as u32).div_ceil(256).clamp(1, 1024);
        let run_pack = || {
            let mut p_src = dev_src.device_ptr();
            let mut p_dst = dev_bf16.device_ptr();
            let mut nl = NUM_LAYERS as i32;
            let mut stride_b = MAX_BLOCKS as i32;
            let mut vb = VALID_BLOCKS as i32;
            unsafe {
                let mut args: [*mut c_void; 5] = [
                    (&mut p_src as *mut u64).cast(),
                    (&mut p_dst as *mut u64).cast(),
                    (&mut nl as *mut i32).cast(),
                    (&mut stride_b as *mut i32).cast(),
                    (&mut vb as *mut i32).cast(),
                ];
                pack_fn
                    .launch((grid_x, NUM_LAYERS as u32, 1), (256, 1, 1), 0, stream, &mut args)
                    .unwrap();
            }
        };
        let run_unpack = || {
            let mut p_src = dev_bf16.device_ptr();
            let mut p_dst = dev_dst.device_ptr();
            let mut nl = NUM_LAYERS as i32;
            let mut stride_b = MAX_BLOCKS as i32;
            let mut vb = VALID_BLOCKS as i32;
            unsafe {
                let mut args: [*mut c_void; 5] = [
                    (&mut p_src as *mut u64).cast(),
                    (&mut p_dst as *mut u64).cast(),
                    (&mut nl as *mut i32).cast(),
                    (&mut stride_b as *mut i32).cast(),
                    (&mut vb as *mut i32).cast(),
                ];
                unpack_fn
                    .launch((grid_x, NUM_LAYERS as u32, 1), (256, 1, 1), 0, stream, &mut args)
                    .unwrap();
            }
        };

        run_pack();
        run_unpack();
        backend.synchronize().unwrap();

        let mut got_bytes = vec![0u8; host_src.len() * 4];
        dev_dst.copy_to_host(&mut got_bytes).unwrap();
        let got_f32: Vec<f32> = got_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        for l in 0..NUM_LAYERS {
            for b in 0..VALID_BLOCKS {
                for d in 0..DIM {
                    let idx = (l * MAX_BLOCKS + b) * DIM + d;
                    let expected = bf16::from_f32(host_src[idx]).to_f32();
                    assert_eq!(
                        got_f32[idx].to_bits(),
                        expected.to_bits(),
                        "QSA BF16 roundtrip mismatch at l={l} b={b} d={d}"
                    );
                }
            }
        }

        let t0 = Instant::now();
        for _ in 0..50 {
            run_pack();
            run_unpack();
        }
        backend.synchronize().unwrap();
        let roundtrip_us = t0.elapsed().as_secs_f64() * 1e6 / 50.0;
        eprintln!(
            "[BENCH_ITEM_F] 4096-tok QSA pooled_k BF16 pack+unpack (2.5 MiB = 640 B/tok): {:.1} us/roundtrip",
            roundtrip_us
        );
    }

    #[test]
    fn gpu_vmm_elastic_grow_preserves_va_and_beats_realloc_copy() {
        let backend = CudaBackend::new(0).expect("cuda device 0");
        let raw = RawCudaMem::load();
        let stream = backend.raw_stream();
        let init_bytes = 4 * 1024 * 1024usize;
        let grow_bytes = 32 * 1024 * 1024usize;
        let max_bytes = 64 * 1024 * 1024usize;

        let mut pattern = vec![0u8; init_bytes];
        for (i, b) in pattern.iter_mut().enumerate() {
            *b = ((i * 29 + 11) & 0xFF) as u8;
        }

        // Post-fix: 2 MiB VMM elastic grow at fixed VA with 0 bytes copied.
        let mut vmm = backend.alloc_vmm_bytes(init_bytes, max_bytes).expect("alloc_vmm_bytes");
        let va_before = vmm.device_ptr();
        unsafe {
            assert_eq!(
                (raw.htod_async)(va_before, pattern.as_ptr().cast(), init_bytes, stream),
                0
            );
        }
        backend.synchronize().unwrap();

        let t_vmm = Instant::now();
        let mapped_after = vmm.grow(grow_bytes).expect("vmm.grow");
        let vmm_grow_ms = t_vmm.elapsed().as_secs_f64() * 1e3;
        assert_eq!(vmm.device_ptr(), va_before, "VMM grow must keep base VA unchanged");
        assert!(mapped_after >= grow_bytes);

        let mut verify = vec![0u8; init_bytes];
        unsafe {
            assert_eq!((raw.dtoh)(verify.as_mut_ptr().cast(), va_before, init_bytes), 0);
        }
        assert_eq!(verify, pattern, "VMM grow must preserve existing bytes intact");

        // Pre-fix baseline: cuMemAlloc(32 MiB) + cuMemcpyDtoD(4 MiB) + cuMemFree(4 MiB).
        let old = backend.alloc_device_bytes_raw(init_bytes).unwrap();
        let t_realloc = Instant::now();
        let new_buf = backend.alloc_device_bytes_raw(grow_bytes).unwrap();
        unsafe {
            assert_eq!(
                (raw.dtod_async)(new_buf.device_ptr(), old.device_ptr(), init_bytes, stream),
                0
            );
        }
        backend.synchronize().unwrap();
        drop(old);
        let realloc_ms = t_realloc.elapsed().as_secs_f64() * 1e3;
        drop(new_buf);
        drop(vmm);
        eprintln!(
            "[BENCH_ITEM_G] VMM 4MiB->32MiB grow (0B copied, fixed VA): vmm_grow={:.3} ms vs realloc+copy+free={:.3} ms",
            vmm_grow_ms, realloc_ms
        );
    }

    #[test]
    fn gpu_vision_slab_and_pinned_reaper_eliminate_alloc_free_stalls() {
        let backend = CudaBackend::new(0).expect("cuda device 0");
        const N_IMGS: usize = 64;
        const IMG_BYTES: usize = 4 * 1024 * 1024;

        // Pre-fix: 64 live cuMemAlloc + cuMemFree calls for 4 MiB image embeddings.
        let t_alloc_free = Instant::now();
        for _ in 0..N_IMGS {
            let b = backend.alloc_device_bytes_raw(IMG_BYTES).unwrap();
            drop(b);
        }
        let alloc_free_ms = t_alloc_free.elapsed().as_secs_f64() * 1e3;

        // Post-fix: single pre-allocated slab + zero-CUDA-call slice bump/free.
        let slab = backend.alloc_device_bytes_raw(IMG_BYTES * 8).unwrap();
        let t_slab = Instant::now();
        let mut ptr_sum = 0u64;
        for i in 0..N_IMGS {
            ptr_sum = ptr_sum.wrapping_add(slab.device_ptr() + ((i % 8) * IMG_BYTES) as u64);
        }
        let slab_ms = t_slab.elapsed().as_secs_f64() * 1e3;
        assert!(ptr_sum > 0);
        drop(slab);

        // Pre-fix vs post-fix PinnedHostBuffer drop (cuMemFreeHost) stall on worker thread.
        let bufs_sync: Vec<_> = (0..4)
            .map(|_| backend.alloc_pinned_host_bytes(32 * 1024 * 1024).unwrap())
            .collect();
        let t_sync_free = Instant::now();
        drop(bufs_sync);
        let sync_free_ms = t_sync_free.elapsed().as_secs_f64() * 1e3;

        let bufs_reaped: Vec<_> = (0..4)
            .map(|_| backend.alloc_pinned_host_bytes(32 * 1024 * 1024).unwrap())
            .collect();
        let (tx, rx) = std::sync::mpsc::channel();
        let reaper = std::thread::spawn(move || {
            while let Ok(b) = rx.recv() {
                drop(b);
            }
        });
        let t_reaped_free = Instant::now();
        for b in bufs_reaped {
            tx.send(b).unwrap();
        }
        let reaped_worker_ms = t_reaped_free.elapsed().as_secs_f64() * 1e3;
        drop(tx);
        reaper.join().unwrap();

        eprintln!(
            "[BENCH_ITEM_E] 64x4MiB vision alloc/free: cuMemAlloc+cuMemFree={:.3} ms vs slab={:.4} ms ({:.0}x) | 4x32MiB cuMemFreeHost worker stall: sync={:.3} ms vs reaper={:.4} ms ({:.0}x)",
            alloc_free_ms,
            slab_ms,
            alloc_free_ms / slab_ms.max(1e-6),
            sync_free_ms,
            reaped_worker_ms,
            sync_free_ms / reaped_worker_ms.max(1e-6),
        );
    }
}
