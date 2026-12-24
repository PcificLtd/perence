mod common;

use std::collections::HashSet;
use std::path::PathBuf;

const EXPECTED_V31_ABI: [(&str, usize, &str); 1] =
    [("lmhead_nvfp4_w4a4_topk32_masked_v31_sm120", 13, "128,2")];

fn kernel_source(filename: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("kernels")
        .join(filename);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn strip_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i += 2;
        } else {
            out.push(bytes[i] as char);
            i += 1;
        }
    }
    out
}

fn matching_close(bytes: &[u8], open_idx: usize, open: u8, close: u8) -> usize {
    let mut depth = 0i32;
    for (i, &ch) in bytes.iter().enumerate().skip(open_idx) {
        if ch == open {
            depth += 1;
        } else if ch == close {
            depth -= 1;
            if depth == 0 {
                return i;
            }
        }
    }
    panic!("unbalanced {}", open as char);
}

struct KernelSig {
    name: String,
    launch_bounds: String,
    params: Vec<String>,
    body: String,
}

fn parse_kernels(src: &str) -> Vec<KernelSig> {
    let clean = strip_comments(src);
    let marker = "extern \"C\" __global__";
    let mut out = Vec::new();
    let mut offset = 0;
    while let Some(pos) = clean[offset..].find(marker) {
        let start = offset + pos + marker.len();
        let void_rel = clean[start..].find(" void ").expect("kernel return type");
        let head = &clean[start..start + void_rel];
        let launch_bounds = head
            .find("__launch_bounds__(")
            .map(|lb| {
                let s = lb + "__launch_bounds__(".len();
                let e = head[s..].find(')').expect("launch bounds close") + s;
                head[s..e].replace(' ', "")
            })
            .unwrap_or_default();
        let name_start = start + void_rel + " void ".len();
        let open = clean[name_start..].find('(').expect("param list") + name_start;
        let name = clean[name_start..open].trim().to_string();
        let bytes = clean.as_bytes();
        let close = matching_close(bytes, open, b'(', b')');
        let params_txt = clean[open + 1..close].trim();
        let params = if params_txt.is_empty() {
            Vec::new()
        } else {
            params_txt
                .split(',')
                .map(|p| p.chars().filter(|c| !c.is_whitespace()).collect())
                .collect()
        };
        let body_open = clean[close..].find('{').expect("kernel body") + close;
        let body_close = matching_close(bytes, body_open, b'{', b'}');
        out.push(KernelSig {
            name,
            launch_bounds,
            params,
            body: clean[body_open..=body_close].to_string(),
        });
        offset = body_close;
    }
    out
}

#[test]
fn v31_abi_names_arg_counts_launch_bounds_and_include_order() {
    let cu = kernel_source("qwen4_sm120.cu");
    let pos_common = cu
        .find("#include \"sm120/common.cuh\"")
        .expect("sm120/common.cuh include in qwen4_sm120.cu");
    let pos_lmhead = cu
        .find("#include \"sm120/lmhead.cuh\"")
        .expect("sm120/lmhead.cuh include in qwen4_sm120.cu");
    assert!(
        pos_lmhead > pos_common,
        "sm120/lmhead.cuh must be included after sm120/common.cuh"
    );

    let all_kernels = parse_kernels(&common::load_all_sm120_sources());
    let mut seen = HashSet::new();
    for k in &all_kernels {
        assert!(seen.insert(k.name.clone()), "duplicate kernel {}", k.name);
    }
    for &(want_name, want_args, want_bounds) in EXPECTED_V31_ABI.iter() {
        let k = all_kernels
            .iter()
            .find(|k| k.name == want_name)
            .unwrap_or_else(|| panic!("missing expected V31 kernel {want_name}"));
        assert_eq!(
            k.params.len(),
            want_args,
            "arg count mismatch for {}",
            k.name
        );
        assert_eq!(
            k.launch_bounds, want_bounds,
            "launch bounds mismatch for {}",
            k.name
        );
        assert_eq!(
            k.body.matches("pdl_wait_primary()").count(),
            1,
            "{} must call pdl_wait_primary() once",
            k.name
        );
        assert_eq!(
            k.body.matches("pdl_launch_dependents()").count(),
            1,
            "{} must call pdl_launch_dependents() once",
            k.name
        );
    }
}

#[test]
fn v31_moe_m64_planner_and_8warp_tile_coverage_are_exact() {
    let counts: Vec<usize> = (0..256)
        .map(|e| match e % 7 {
            0 => 0,
            1 => 1,
            2 => 63,
            3 => 64,
            4 => 65,
            5 => 129,
            _ => 19,
        })
        .collect();
    let total_rows: usize = counts.iter().sum();
    let mut offsets = vec![0usize; 257];
    for e in 0..256 {
        offsets[e + 1] = offsets[e] + counts[e].div_ceil(64);
    }
    assert!(
        offsets[256] <= total_rows / 64 + 256,
        "tile count {} exceeded launch grid bound {}",
        offsets[256],
        total_rows / 64 + 256
    );
    let mut visited = [[0u32; 64]; 64];
    for tid in 0..256 {
        let warp = tid >> 5;
        let m_grp = warp >> 2;
        let n_grp = warp & 3;
        let lane = tid & 31;
        let g = lane >> 2;
        let tq = lane & 3;
        for mt in 0..2 {
            let r_lo = m_grp * 32 + mt * 16 + g;
            let r_hi = r_lo + 8;
            for nt in 0..2 {
                let col0 = n_grp * 16 + nt * 8 + (tq << 1);
                visited[r_lo][col0] += 1;
                visited[r_lo][col0 + 1] += 1;
                visited[r_hi][col0] += 1;
                visited[r_hi][col0 + 1] += 1;
            }
        }
    }
    for (r, row) in visited.iter().enumerate() {
        for (c, &cnt) in row.iter().enumerate() {
            assert_eq!(
                cnt, 1,
                "64x64 epilogue element ({r}, {c}) written {cnt} times"
            );
        }
    }
}

#[test]
fn v31_pre_topk_bitmask_rescues_low_ranked_legal_token() {
    let vocab = 4096usize;
    let legal_id = 3777usize;
    let mut logits = vec![5.0f32; vocab];
    logits[legal_id] = -2.5;
    let mut mask = vec![0u32; vocab.div_ceil(32)];
    mask[legal_id >> 5] |= 1u32 << (legal_id & 31);

    let mut best = (f32::NEG_INFINITY, -1i32);
    for (vid, &v) in logits.iter().enumerate() {
        let allowed = ((mask[vid >> 5] >> (vid & 31)) & 1) != 0;
        let masked = if allowed { v } else { f32::NEG_INFINITY };
        if masked > best.0 {
            best = (masked, vid as i32);
        }
    }
    assert_eq!(best.1, legal_id as i32);
    assert!((best.0 - (-2.5)).abs() < 1e-6);
}

#[cfg(feature = "cuda")]
mod cuda_numerical {
    use std::ffi::c_void;
    use std::path::PathBuf;
    use std::process::Command;
    use std::sync::OnceLock;

    use qwen4_kernels::{
        ComputeBackend as _, CudaBackend, decode_fp8_e4m3, decode_nvfp4_e2m1, encode_fp8_e4m3,
    };

    static V31_CUBIN: OnceLock<Vec<u8>> = OnceLock::new();

    fn compile_sm120_cubin(backend: &CudaBackend) -> &'static [u8] {
        V31_CUBIN.get_or_init(|| {
            if let Some(path) = std::env::var_os("QWEN4_TEST_CUBIN") {
                return std::fs::read(path).expect("read QWEN4_TEST_CUBIN");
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
            let out_path = std::env::temp_dir()
                .join(format!("qwen4_v31_tdd_{arch}_{}.cubin", std::process::id()));
            let nvcc = std::env::var("NVCC").unwrap_or_else(|_| "/usr/local/cuda/bin/nvcc".into());
            let status = Command::new(&nvcc)
                .args(qwen4_kernels::nvcc_cubin_args(
                    props.sm_major,
                    props.sm_minor,
                ))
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
            let bytes = std::fs::read(&out_path).expect("read compiled v31 cubin");
            let _ = std::fs::remove_file(&out_path);
            bytes
        })
    }

    macro_rules! grid {
        ($f:expr, $backend:expr, $grid:expr, $threads:expr, $($arg:expr),+ $(,)?) => {
            unsafe {
                $f.launch($grid, ($threads, 1, 1), 0, $backend.raw_stream(),
                    &mut [$(std::ptr::from_ref(&$arg).cast_mut().cast()),+]).unwrap()
            }
        }
    }

    fn upload<T: bytemuck::Pod>(backend: &CudaBackend, data: &[T]) -> qwen4_kernels::DeviceBuffer {
        let mut dst = backend.alloc_device_bytes_raw(size_of_val(data)).unwrap();
        dst.copy_from_host(bytemuck::cast_slice(data)).unwrap();
        dst
    }

    fn read<T: bytemuck::Pod>(buf: &qwen4_kernels::DeviceBuffer) -> Vec<T> {
        let mut v = vec![T::zeroed(); buf.bytes() / size_of::<T>()];
        buf.copy_to_host(bytemuck::cast_slice_mut(&mut v)).unwrap();
        v
    }

    #[test]
    fn gpu_moe_plan_tiles_m64_matches_cpu_exact() {
        let backend = CudaBackend::new(0).unwrap();
        let module = backend
            .load_cubin_module(compile_sm120_cubin(&backend))
            .unwrap();
        let (f, blocks) = match module.get_function("moe_plan_two_widths_pro6000_sm120a") {
            Ok(f) => (f, 32),
            Err(_) => (
                module
                    .get_function("moe_group_and_plan_tiles_v34_sm120")
                    .unwrap(),
                1,
            ),
        };
        let dual = blocks == 32;
        for rows in [447, 448, 1952, 1953, 2048, 2049, 12288] {
            let ids: Vec<i32> = (0..256i32)
                .flat_map(|e| std::iter::repeat_n(e, (e as usize * 37) % 195))
                .cycle()
                .take(rows * 8)
                .collect();
            let mut counts = vec![0i32; 256];
            for &id in &ids {
                counts[id as usize] += 1;
            }
            let d_ids = upload(&backend, &ids);
            let d_counts = backend.alloc_device_bytes_raw(256 * 4).unwrap();
            let offsets = backend.alloc_device_bytes_raw(256 * 4).unwrap();
            let slots = backend.alloc_device_bytes_raw(ids.len() * 4).unwrap();
            let active = backend.alloc_device_bytes_raw(257 * 4).unwrap();
            let tiles = backend.alloc_device_bytes_raw(260 * 4).unwrap();
            grid!(
                f,
                backend,
                (blocks, 1, 1),
                256,
                d_ids.device_ptr(),
                d_counts.device_ptr(),
                offsets.device_ptr(),
                slots.device_ptr(),
                active.device_ptr(),
                tiles.device_ptr(),
                (ids.len() / 8) as i32
            );
            backend.synchronize().unwrap();
            assert_eq!(read::<i32>(&d_counts), counts);
            let off = read::<i32>(&offsets);
            let got = read::<i32>(&tiles);
            let mut sorted = read::<i32>(&slots);
            let experts = read::<i32>(&active);
            let mut start = 0;
            let mut tile = 0;
            let mut short = 0;
            for (e, &n) in counts.iter().enumerate() {
                assert_eq!(off[e], start);
                if dual {
                    assert_eq!(experts[e], tile);
                    if rows <= 2048 {
                        assert_eq!(got[e], short);
                    }
                } else {
                    assert_eq!(got[e], tile);
                    assert_eq!(experts[e], if n > 0 { e as i32 } else { -1 });
                }
                for &tok in &sorted[start as usize..(start + n) as usize] {
                    assert_eq!(ids[tok as usize], e as i32);
                }
                tile += (n + 63) / 64;
                short += (n + 15) / 16;
                start += n;
            }
            if dual {
                assert_eq!(experts[256], tile);
                if rows <= 2048 {
                    assert_eq!(got[256], short);
                }
            } else {
                assert_eq!(got[256], tile);
            }
            sorted.sort_unstable();
            assert!(sorted.iter().enumerate().all(|(i, &v)| v == i as i32));
        }
    }

    #[test]
    fn gpu_nvfp4_gemm_bf16_tc_v28_matches_cpu_ref_for_b9_b12_b15() {
        let backend = CudaBackend::new(0).expect("cuda device 0");
        let module = backend
            .load_cubin_module(compile_sm120_cubin(&backend))
            .expect("load cubin");
        let func = module
            .get_function("nvfp4_gemm_bf16_tc_v28_sm120")
            .expect("get nvfp4_gemm_bf16_tc_v28_sm120");

        let n = 128usize;
        let k = 512usize;
        let n_blocks = k / 16;
        let mut w_packed = vec![0u8; n * (k / 2)];
        let mut w_scales = vec![0u8; n * n_blocks];
        for (i, b) in w_packed.iter_mut().enumerate() {
            let lo = ((i * 5 + 3) % 16) as u8;
            let hi = ((i * 7 + 1) % 16) as u8;
            *b = (hi << 4) | lo;
        }
        for (i, s) in w_scales.iter_mut().enumerate() {
            *s = encode_fp8_e4m3(0.25 + ((i % 7) as f32) * 0.125);
        }
        let tensor_scale = 0.75f32;

        let mut d_wp = backend.alloc_device_bytes_raw(w_packed.len()).unwrap();
        let mut d_ws = backend.alloc_device_bytes_raw(w_scales.len()).unwrap();
        d_wp.copy_from_host(&w_packed).unwrap();
        d_ws.copy_from_host(&w_scales).unwrap();

        for b in [9usize, 12, 15, 16, 17, 31, 32, 33] {
            let x: Vec<f32> = (0..b * k)
                .map(|i| (((i * 13) % 29) as f32 - 14.0) * 0.05)
                .collect();
            let mut want = vec![0.0f32; b * n];
            for row in 0..b {
                for col in 0..n {
                    let mut acc = 0.0f32;
                    for blk in 0..n_blocks {
                        let sc = decode_fp8_e4m3(w_scales[col * n_blocks + blk]);
                        for j in 0..8 {
                            let byte = w_packed[col * (k / 2) + blk * 8 + j];
                            let w0 = decode_nvfp4_e2m1(byte & 0x0f) * sc;
                            let w1 = decode_nvfp4_e2m1(byte >> 4) * sc;
                            let x_at = |offset| {
                                half::bf16::from_f32(x[row * k + blk * 16 + 2 * j + offset])
                                    .to_f32()
                            };
                            acc += w0 * x_at(0usize) + w1 * x_at(1usize);
                        }
                    }
                    want[row * n + col] = acc * tensor_scale;
                }
            }

            let mut d_x = backend.alloc_device_bytes_raw(x.len() * 4).unwrap();
            let d_y = backend.alloc_device_bytes_raw(b * n * 4).unwrap();
            d_x.copy_from_host(bytemuck::cast_slice(&x)).unwrap();

            let mut p_wp = d_wp.device_ptr();
            let mut p_ws = d_ws.device_ptr();
            let mut ts_arg = tensor_scale;
            let mut p_x = d_x.device_ptr();
            let mut p_y = d_y.device_ptr();
            let mut b_arg = b as i32;
            let mut n_arg = n as i32;
            let mut k_arg = k as i32;
            let mut args: [*mut c_void; 8] = [
                (&mut p_wp as *mut u64).cast(),
                (&mut p_ws as *mut u64).cast(),
                (&mut ts_arg as *mut f32).cast(),
                (&mut p_x as *mut u64).cast(),
                (&mut p_y as *mut u64).cast(),
                (&mut b_arg as *mut i32).cast(),
                (&mut n_arg as *mut i32).cast(),
                (&mut k_arg as *mut i32).cast(),
            ];
            unsafe {
                func.launch(
                    ((n as u32).div_ceil(64), (b as u32).div_ceil(32), 1),
                    (128, 1, 1),
                    0,
                    backend.raw_stream(),
                    &mut args,
                )
                .unwrap();
            }
            backend.synchronize().unwrap();
            let mut got = vec![0.0f32; b * n];
            d_y.copy_to_host(bytemuck::cast_slice_mut(&mut got))
                .unwrap();
            let max_err = got
                .iter()
                .zip(want.iter())
                .map(|(a, e)| (a - e).abs())
                .fold(0.0f32, f32::max);
            assert!(
                got.iter().all(|v| v.is_finite()) && max_err < 1e-3,
                "nvfp4_gemm_bf16_tc_v28 B={b} max_err={max_err}"
            );
        }
    }

    fn check_vocab_mask(allowed: &[Vec<usize>]) {
        let backend = CudaBackend::new(0).expect("cuda device 0");
        let module = backend
            .load_cubin_module(compile_sm120_cubin(&backend))
            .expect("load cubin");
        let quant = module
            .get_function("nvfp4_quantize_rows_v26_sm120")
            .expect("nvfp4_quantize_rows_v26_sm120");
        let lmhead = module
            .get_function("lmhead_nvfp4_w4a4_topk32_masked_v31_sm120")
            .expect("lmhead_nvfp4_w4a4_topk32_masked_v31_sm120");

        let b = allowed.len();
        let v = 4096usize;
        let k = 2048usize;
        let nvb = 4usize;
        let legal_id = 3777usize;

        let act_f32 = vec![1.0f32; b * k];
        let mut d_act_f32 = backend.alloc_device_bytes_raw(act_f32.len() * 4).unwrap();
        d_act_f32
            .copy_from_host(bytemuck::cast_slice(&act_f32))
            .unwrap();
        let d_act_pk = backend.alloc_device_bytes_raw(b * (k / 2)).unwrap();
        let d_act_sc = backend.alloc_device_bytes_raw(b * (k / 16)).unwrap();
        let d_act_gs = backend.alloc_device_bytes_raw(b * 4).unwrap();

        let mut p_f32 = d_act_f32.device_ptr();
        let mut p_bf16 = 0u64;
        let mut p_apk = d_act_pk.device_ptr();
        let mut p_asc = d_act_sc.device_ptr();
        let mut p_ags = d_act_gs.device_ptr();
        let mut nr = b as i32;
        let mut ka = k as i32;
        let mut qargs: [*mut c_void; 7] = [
            (&mut p_f32 as *mut u64).cast(),
            (&mut p_bf16 as *mut u64).cast(),
            (&mut p_apk as *mut u64).cast(),
            (&mut p_asc as *mut u64).cast(),
            (&mut p_ags as *mut u64).cast(),
            (&mut nr as *mut i32).cast(),
            (&mut ka as *mut i32).cast(),
        ];
        unsafe {
            quant
                .launch(
                    (b as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    backend.raw_stream(),
                    &mut qargs,
                )
                .unwrap();
        }

        let mut w_pk = vec![0x22u8; v * (k / 2)];
        for byte in &mut w_pk[legal_id * (k / 2)..(legal_id + 1) * (k / 2)] {
            *byte = 0xAAu8;
        }
        let w_sc = vec![encode_fp8_e4m3(1.0); v * (k / 16)];
        let w_ts = [1.0f32];
        let mut d_wpk = backend.alloc_device_bytes_raw(w_pk.len()).unwrap();
        let mut d_wsc = backend.alloc_device_bytes_raw(w_sc.len()).unwrap();
        let mut d_wts = backend.alloc_device_bytes_raw(4).unwrap();
        d_wpk.copy_from_host(&w_pk).unwrap();
        d_wsc.copy_from_host(&w_sc).unwrap();
        d_wts.copy_from_host(bytemuck::cast_slice(&w_ts)).unwrap();

        let mask_words = v.div_ceil(32);
        let mut mask = vec![0u32; b * mask_words];
        for (row, ids) in allowed.iter().enumerate() {
            for &id in ids {
                mask[row * mask_words + (id >> 5)] |= 1u32 << (id & 31);
            }
        }
        let mut d_mask = backend.alloc_device_bytes_raw(mask.len() * 4).unwrap();
        d_mask.copy_from_host(bytemuck::cast_slice(&mask)).unwrap();

        let d_ovals = backend.alloc_device_bytes_raw(b * nvb * 32 * 4).unwrap();
        let d_oids = backend.alloc_device_bytes_raw(b * nvb * 32 * 4).unwrap();

        let mut p_wpk = d_wpk.device_ptr();
        let mut p_wsc = d_wsc.device_ptr();
        let mut p_wts = d_wts.device_ptr();
        let mut p_ov = d_ovals.device_ptr();
        let mut p_oi = d_oids.device_ptr();
        let mut b_arg = b as i32;
        let mut v_arg = v as i32;
        let mut nvb_arg = nvb as i32;
        let mut p_mask = d_mask.device_ptr();
        let mut mw_arg = mask_words as i32;
        let mut largs: [*mut c_void; 13] = [
            (&mut p_apk as *mut u64).cast(),
            (&mut p_asc as *mut u64).cast(),
            (&mut p_ags as *mut u64).cast(),
            (&mut p_wpk as *mut u64).cast(),
            (&mut p_wsc as *mut u64).cast(),
            (&mut p_wts as *mut u64).cast(),
            (&mut p_ov as *mut u64).cast(),
            (&mut p_oi as *mut u64).cast(),
            (&mut b_arg as *mut i32).cast(),
            (&mut v_arg as *mut i32).cast(),
            (&mut nvb_arg as *mut i32).cast(),
            (&mut p_mask as *mut u64).cast(),
            (&mut mw_arg as *mut i32).cast(),
        ];
        unsafe {
            lmhead
                .launch(
                    (nvb as u32, (b as u32).div_ceil(32), 1),
                    (128, 1, 1),
                    0,
                    backend.raw_stream(),
                    &mut largs,
                )
                .unwrap();
        }
        backend.synchronize().unwrap();

        let mut h_vals = vec![0.0f32; b * nvb * 32];
        let mut h_ids = vec![0i32; b * nvb * 32];
        d_ovals
            .copy_to_host(bytemuck::cast_slice_mut(&mut h_vals))
            .unwrap();
        d_oids
            .copy_to_host(bytemuck::cast_slice_mut(&mut h_ids))
            .unwrap();
        for row in 0..b {
            let mut found = Vec::new();
            for j in 0..nvb * 32 {
                let id = h_ids[row * nvb * 32 + j];
                if id >= 0 {
                    found.push((id, h_vals[row * nvb * 32 + j]));
                }
            }
            found.sort_by_key(|(id, _)| *id);
            assert_eq!(found.len(), allowed[row].len());
            for ((id, score), &want) in found.into_iter().zip(&allowed[row]) {
                assert_eq!(id as usize, want, "wrong id for row {row}");
                assert!(score.is_finite() && score != 0.0);
                assert_eq!(score.is_sign_negative(), want == legal_id);
            }
        }
    }

    #[test]
    fn gpu_fused_vocab_bitmask_v31_matches_cpu_exact() {
        let allowed = (0..4)
            .map(|r| vec![0, 7, 31, 32, 1023, 3777 + r])
            .collect::<Vec<_>>();
        check_vocab_mask(&allowed);
        check_vocab_mask(&[vec![], vec![32], vec![63, 64], vec![4095]]);
    }

    #[test]
    fn gpu_lmhead_masked_v31_rescues_low_ranked_legal_token() {
        check_vocab_mask(&[vec![3777], vec![3777]]);
    }

    fn exact_experts(prefill: bool, counts: &[i32]) {
        let backend = CudaBackend::new(0).unwrap();
        let module = backend
            .load_cubin_module(compile_sm120_cubin(&backend))
            .unwrap();
        let slots = counts.iter().sum::<i32>() as usize;
        let rows = slots / 8;
        let n = counts.len();
        let mut sorted = vec![];
        let mut by_slot = vec![usize::MAX; slots];
        let mut starts = vec![0i32; 256];
        let mut tiles = vec![0i32; 260];
        let mut groups = vec![-1i32; 128];
        let mut offsets = vec![slots as i32; 129];
        let mut active = 0;
        for e in 0..256 {
            starts[e] = sorted.len() as i32;
            let count = counts.get(e).copied().unwrap_or_default();
            tiles[e + 1] = tiles[e] + (count + 63) / 64;
            if count > 0 {
                groups[active] = e as i32;
                offsets[active] = sorted.len() as i32;
                active += 1;
            }
            for _ in 0..count {
                let slot = (sorted.len() * 13 + 5) % slots;
                assert_eq!(by_slot[slot], usize::MAX);
                by_slot[slot] = e;
                sorted.push(slot as i32);
            }
        }
        sorted.resize(128, -1);
        let gate = upload(&backend, &vec![0x22u8; n * 512 * 1024]);
        let up = upload(
            &backend,
            &(0..n)
                .flat_map(|e| {
                    std::iter::repeat_n(if e % 2 == 0 { 0x22u8 } else { 0xaau8 }, 512 * 1024)
                })
                .collect::<Vec<_>>(),
        );
        let down = upload(
            &backend,
            &(0..n * 2048)
                .flat_map(|j| std::iter::repeat_n(if j % 2 == 0 { 0x22u8 } else { 0xaau8 }, 256))
                .collect::<Vec<_>>(),
        );
        let sc = upload(&backend, &vec![encode_fp8_e4m3(1.0); n * 512 * 128]);
        let gs = upload(&backend, &vec![1.0f32 / 32.0; n]);
        let us = upload(
            &backend,
            &(1..=n)
                .map(|i| (3 * i) as f32 / 65536.0)
                .collect::<Vec<_>>(),
        );
        let ds = upload(&backend, &vec![1.0f32 / 512.0; n]);
        let weight: Vec<f32> = (0..slots).map(|i| (1 + i % 8) as f32 / 64.0).collect();
        let dw = upload(&backend, &weight);
        let perm = upload(&backend, &sorted);
        let out = upload(&backend, &vec![0.0f32; rows * 2048]);
        let x = |row: usize| (1 << (row % 3)) as f32;
        let oracle = |slot: usize| {
            let e = by_slot[slot];
            let sign = if e % 2 == 0 { 1.0 } else { -1.0 };
            sign * 6.0 * (e + 1) as f32 * x(slot / 8).powi(2)
        };
        if prefill {
            let gu = module
                .get_function("moe_w4a4_tma_gate_up_swiglu_quant_v34_sm120")
                .unwrap();
            let dn = module
                .get_function("moe_w4a4_tma_down_reduce_v34_sm120")
                .unwrap();
            let mut padded = [0i32; 256];
            padded[..n].copy_from_slice(counts);
            let cnt = upload(&backend, &padded);
            let off = upload(&backend, &starts);
            let tile = upload(&backend, &tiles);
            let packed = upload(&backend, &vec![0x22u8; rows * 1024]);
            let scales = upload(
                &backend,
                &(0..rows * 128)
                    .map(|i| encode_fp8_e4m3(x(i / 128)))
                    .collect::<Vec<_>>(),
            );
            let global = upload(&backend, &vec![1.0f32; rows]);
            let mid = backend.alloc_device_bytes_raw(slots * 256).unwrap();
            let ms = backend.alloc_device_bytes_raw(slots * 32).unwrap();
            let mg = backend.alloc_device_bytes_raw(slots * 4).unwrap();
            let sms = backend.device_properties().sm_count as u32;
            grid!(
                gu,
                backend,
                (2 * sms, 1, 1),
                256,
                gate.device_ptr(),
                sc.device_ptr(),
                gs.device_ptr(),
                up.device_ptr(),
                sc.device_ptr(),
                us.device_ptr(),
                cnt.device_ptr(),
                off.device_ptr(),
                tile.device_ptr(),
                perm.device_ptr(),
                packed.device_ptr(),
                scales.device_ptr(),
                global.device_ptr(),
                mid.device_ptr(),
                ms.device_ptr(),
                mg.device_ptr(),
                0u64,
                0u64,
                out.device_ptr(),
                rows as i32
            );
            grid!(
                dn,
                backend,
                (3 * sms, 1, 1),
                256,
                down.device_ptr(),
                sc.device_ptr(),
                ds.device_ptr(),
                cnt.device_ptr(),
                off.device_ptr(),
                tile.device_ptr(),
                perm.device_ptr(),
                dw.device_ptr(),
                mid.device_ptr(),
                ms.device_ptr(),
                mg.device_ptr(),
                out.device_ptr()
            );
            backend.synchronize().unwrap();
            let mids = read::<u8>(&mid);
            let scales = read::<u8>(&ms);
            assert_eq!(read::<f32>(&mg), vec![1.0; slots]);
            for i in 0..slots {
                let expected = oracle(i);
                let code = if expected < 0.0 { 0xff } else { 0x77 };
                assert_eq!(
                    &mids[i * 256..(i + 1) * 256],
                    &[code; 256],
                    "packed slot {i}"
                );
                assert_eq!(
                    &scales[i * 32..(i + 1) * 32],
                    &[encode_fp8_e4m3(expected.abs() / 6.0); 32],
                    "scale {i}"
                );
            }
        } else {
            let gu = module
                .get_function("moe_nvfp4_gate_up_swiglu_v33_sm120")
                .unwrap();
            let (dn, cols) = match module.get_function("moe_nvfp4_down_atomic_pair_pro6000_sm120a")
            {
                Ok(f) => (f, 64),
                Err(_) => (
                    module
                        .get_function("moe_nvfp4_down_atomic_v32_sm120")
                        .unwrap(),
                    32,
                ),
            };
            let cnt = upload(&backend, &[active as i32]);
            let grp = upload(&backend, &groups);
            let off = upload(&backend, &offsets);
            let input = upload(
                &backend,
                &(0..rows * 2048)
                    .map(|i| half::f16::from_f32(x(i / 2048)).to_bits())
                    .collect::<Vec<_>>(),
            );
            let mid = backend.alloc_device_bytes_raw(slots * 512 * 2).unwrap();
            grid!(
                gu,
                backend,
                (64, slots as u32, 1),
                256,
                gate.device_ptr(),
                sc.device_ptr(),
                gs.device_ptr(),
                up.device_ptr(),
                sc.device_ptr(),
                us.device_ptr(),
                cnt.device_ptr(),
                grp.device_ptr(),
                off.device_ptr(),
                perm.device_ptr(),
                input.device_ptr(),
                mid.device_ptr()
            );
            grid!(
                dn,
                backend,
                (cols, slots as u32, 1),
                256,
                down.device_ptr(),
                sc.device_ptr(),
                ds.device_ptr(),
                cnt.device_ptr(),
                grp.device_ptr(),
                off.device_ptr(),
                perm.device_ptr(),
                dw.device_ptr(),
                mid.device_ptr(),
                out.device_ptr()
            );
            backend.synchronize().unwrap();
            for (i, &word) in read::<u16>(&mid).iter().enumerate() {
                assert_eq!(
                    word,
                    half::bf16::from_f32(oracle(i / 512)).to_bits(),
                    "middle output {i}"
                );
            }
        }
        for (row, values) in read::<f32>(&out).as_chunks::<2048>().0.iter().enumerate() {
            let sum: f32 = (row * 8..row * 8 + 8).map(|i| oracle(i) * weight[i]).sum();
            for (col, &actual) in values.iter().enumerate() {
                assert_eq!(
                    actual,
                    if col % 2 == 0 { sum } else { -sum },
                    "row {row} col {col}"
                );
            }
        }
    }

    #[test]
    fn gpu_moe_m64_live_quantization_and_reduction_are_exact_for_64_routed_rows() {
        exact_experts(true, &[64, 64]);
        exact_experts(true, &[0, 7, 25, 73, 7]);
    }

    #[test]
    fn gpu_moe_w4a16_live_matches_cpu_exactly_across_small_medium_and_hot_experts() {
        exact_experts(false, &[0, 7, 25, 73, 7]);
        exact_experts(false, &[1, 2, 3, 4, 5, 6, 7, 36]);
    }

    #[test]
    fn gpu_dflash2_attn_partial_v34_clamps_ctx_from_and_ignores_poisoned_prefix() {
        let backend = CudaBackend::new(0).expect("cuda device 0");
        let module = backend
            .load_cubin_module(compile_sm120_cubin(&backend))
            .expect("load cubin");
        let attn = module
            .get_function("dflash2_attn_sliding_1x_qkt_v34_sm120")
            .expect("dflash2_attn_sliding_1x_qkt_v34_sm120");
        let reduce = module
            .get_function("dflash2_attn_splitkv_reduce_v15_sm120")
            .expect("dflash2_attn_splitkv_reduce_v15_sm120");

        let c_slots = 2usize;
        let block_size = 8usize;
        let num_splits = 2usize;
        let ring_stride_elems = 2048 * 2 * 128;
        let prefix_lens = [512i32, 300i32];
        let ctx_from = [384i32, 200i32];
        let slot_ids = [0i32, 1i32];

        let qkv_elems = c_slots * block_size * 2560;
        let qkv_bf16: Vec<u16> = (0..qkv_elems)
            .map(|i| half::bf16::from_f32((((i * 7) % 19) as f32 - 9.0) * 0.05).to_bits())
            .collect();
        let nan_bits = half::bf16::NAN.to_bits();
        let mut k_rings = vec![nan_bits; c_slots * ring_stride_elems];
        let mut v_rings = vec![nan_bits; c_slots * ring_stride_elems];
        for s in 0..c_slots {
            for pos in ctx_from[s] as usize..prefix_lens[s] as usize {
                let slot_pos = pos & 2047;
                let base = s * ring_stride_elems + slot_pos * 2 * 128;
                for j in 0..256 {
                    k_rings[base + j] =
                        half::bf16::from_f32((((pos + j) % 17) as f32 - 8.0) * 0.05).to_bits();
                    v_rings[base + j] =
                        half::bf16::from_f32((((pos * 3 + j) % 13) as f32 - 6.0) * 0.05).to_bits();
                }
            }
        }

        let alloc_copy = |bytes: &[u8]| {
            let mut buf = backend.alloc_device_bytes_raw(bytes.len()).unwrap();
            buf.copy_from_host(bytes).unwrap();
            buf
        };
        let d_qkv = alloc_copy(bytemuck::cast_slice(&qkv_bf16));
        let d_kr = alloc_copy(bytemuck::cast_slice(&k_rings));
        let d_vr = alloc_copy(bytemuck::cast_slice(&v_rings));
        let d_plen = alloc_copy(bytemuck::cast_slice(&prefix_lens));
        let d_cfrom = alloc_copy(bytemuck::cast_slice(&ctx_from));
        let d_sids = alloc_copy(bytemuck::cast_slice(&slot_ids));

        let total_toks = c_slots * block_size;
        let d_out = backend
            .alloc_device_bytes_raw(total_toks * 16 * 128 * 2)
            .unwrap();
        let d_pout = backend
            .alloc_device_bytes_raw(total_toks * 16 * num_splits * 128 * 4)
            .unwrap();
        let d_pm = backend
            .alloc_device_bytes_raw(total_toks * 16 * num_splits * 4)
            .unwrap();
        let d_pl = backend
            .alloc_device_bytes_raw(total_toks * 16 * num_splits * 4)
            .unwrap();

        let mut p_qkv = d_qkv.device_ptr();
        let mut p_kr = d_kr.device_ptr();
        let mut p_vr = d_vr.device_ptr();
        let mut p_plen = d_plen.device_ptr();
        let mut p_cfrom = d_cfrom.device_ptr();
        let mut p_sids = d_sids.device_ptr();
        let mut p_out = d_out.device_ptr();
        let mut p_pout = d_pout.device_ptr();
        let mut p_pm = d_pm.device_ptr();
        let mut p_pl = d_pl.device_ptr();
        let mut ns_arg = num_splits as i32;
        let mut causal_arg = 1i32;
        let mut blk_arg = block_size as i32;
        let mut stride_arg = ring_stride_elems as i32;
        let mut args: [*mut c_void; 14] = [
            (&mut p_qkv as *mut u64).cast(),
            (&mut p_kr as *mut u64).cast(),
            (&mut p_vr as *mut u64).cast(),
            (&mut p_plen as *mut u64).cast(),
            (&mut p_cfrom as *mut u64).cast(),
            (&mut p_sids as *mut u64).cast(),
            (&mut p_out as *mut u64).cast(),
            (&mut p_pout as *mut u64).cast(),
            (&mut p_pm as *mut u64).cast(),
            (&mut p_pl as *mut u64).cast(),
            (&mut ns_arg as *mut i32).cast(),
            (&mut causal_arg as *mut i32).cast(),
            (&mut blk_arg as *mut i32).cast(),
            (&mut stride_arg as *mut i32).cast(),
        ];
        unsafe {
            attn.launch(
                (2, num_splits as u32, (c_slots * (block_size / 2)) as u32),
                (128, 1, 1),
                0,
                backend.raw_stream(),
                &mut args,
            )
            .unwrap();
        }
        let mut b_tot = total_toks as i32;
        let mut rargs: [*mut c_void; 6] = [
            (&mut p_pout as *mut u64).cast(),
            (&mut p_pm as *mut u64).cast(),
            (&mut p_pl as *mut u64).cast(),
            (&mut p_out as *mut u64).cast(),
            (&mut ns_arg as *mut i32).cast(),
            (&mut b_tot as *mut i32).cast(),
        ];
        unsafe {
            reduce
                .launch(
                    (16, total_toks as u32, 1),
                    (128, 1, 1),
                    0,
                    backend.raw_stream(),
                    &mut rargs,
                )
                .unwrap();
        }
        backend.synchronize().unwrap();

        let mut h_out = vec![0u16; total_toks * 16 * 128];
        d_out
            .copy_to_host(bytemuck::cast_slice_mut(&mut h_out))
            .unwrap();
        assert!(
            h_out
                .iter()
                .all(|&bits| half::bf16::from_bits(bits).to_f32().is_finite()),
            "dflash2_attn_partial_v34 leaked NaN from poisoned [0..ctx_from) ring prefix!"
        );
    }
}

#[test]
fn v31_masked_lmhead_guards_unused_m_tile_smem_loads() {
    let src = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("kernels")
            .join("sm120/lmhead.cuh"),
    )
    .expect("read sm120/lmhead.cuh");
    let squashed: String = src.chars().filter(|c| !c.is_whitespace()).collect();
    assert!(
        squashed.contains("if(row0+mt*16<B){constintr=mt*16+g;constuint32_taf0=lds_b32_v26("),
        "lmhead_nvfp4_w4a4_topk32_masked_v31_sm120 must guard empty M_TILES SMEM loads"
    );
}
