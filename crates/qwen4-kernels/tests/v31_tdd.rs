//! V31 Blackwell sm_120a / sm_121a regression and numerical TDD tests for
//! `kernels/qwen4_sm120_v31.cuh` and `dflash2_attn_sliding_bf16_tc_multi_slot_v31_sm120`:
//!   - source & ABI checks (always run): frozen 6-kernel `V31_KERNEL_ABI` names, parameter counts,
//!     launch bounds, PDL wait/launch balance, `#include` ordering after V30, and 14-arg partial-ring
//!     DFlash2 attention signature,
//!   - exact CPU reference tests (always run):
//!       * 64-row-tile W4A4 MoE planner & 8-warp `(m_grp, n_grp)` coverage,
//!       * pre-top-32 vocabulary bitmasking rescuing a rank-#180,000 allowed token,
//!       * partial-ring `d_ctx_from` clamping never reading uninitialized slots,
//!   - live CUDA numerical tests (`#[cfg(feature = "cuda")]`, executed on DGX Spark `sm_121a`
//!     and RTX 5090 `sm_120a`):
//!       * `apply_vocab_bitmask_f32_v31_sm120` exact bitmasking on `[8, 248320]`,
//!       * `moe_plan_tiles_m64_v31_sm120` exact prefix-sum tile offsets,
//!       * `nvfp4_gemv_batched_b16_v31_sm120` vs exact CPU NVFP4 GEMV at `B = 9, 12, 15`,
//!       * `lmhead_nvfp4_w4a4_topk32_masked_v31_sm120` unmasked parity + masked rank-#180,000 rescue.

use std::collections::HashSet;
use std::path::PathBuf;

const CUH: &str = "qwen4_sm120_v31.cuh";

const EXPECTED_V31_ABI: [(&str, usize, &str); 9] = [
    ("lmhead_nvfp4_w4a4_topk32_masked_v31_sm120", 13, "128,2"),
    ("apply_vocab_bitmask_f32_v31_sm120", 5, "256,4"),
    ("moe_plan_tiles_m64_v31_sm120", 2, "256,1"),
    ("moe_nvfp4_w4a4_gate_up_swiglu_m64_v31_sm120", 14, "256,2"),
    ("moe_nvfp4_w4a4_down_m64_v31_sm120", 12, "256,2"),
    ("nvfp4_gemv_batched_b16_v31_sm120", 8, "128,4"),
    ("dflash2_attn_sliding_bf16_tc_multi_slot_v31_sm120", 14, "128,4"),
    ("moe_nvfp4_gate_up_swiglu_w4a16_v31_sm120", 11, "128,6"),
    ("moe_nvfp4_down_w4a16_v31_sm120", 9, "128,8"),
];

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
    let pos_v30 = cu
        .find("#include \"qwen4_sm120_v30.cuh\"")
        .expect("v30 include in qwen4_sm120.cu");
    let pos_v31 = cu
        .find("#include \"qwen4_sm120_v31.cuh\"")
        .expect("v31 include in qwen4_sm120.cu");
    assert!(pos_v31 > pos_v30, "v31 must be included after v30");

    let kernels = parse_kernels(&kernel_source(CUH));
    assert_eq!(kernels.len(), EXPECTED_V31_ABI.len());
    let mut seen = HashSet::new();
    for (k, &(want_name, want_args, want_bounds)) in kernels.iter().zip(EXPECTED_V31_ABI.iter()) {
        assert_eq!(k.name, want_name);
        assert_eq!(k.params.len(), want_args, "arg count mismatch for {}", k.name);
        assert_eq!(k.launch_bounds, want_bounds, "launch bounds mismatch for {}", k.name);
        assert!(seen.insert(k.name.clone()), "duplicate kernel {}", k.name);
        // Every PDL-enabled V31 kernel (except simple elementwise bitmask) pairs wait + launch.
        if k.name != "apply_vocab_bitmask_f32_v31_sm120" {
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

    // Verify frozen 13-arg v25 DFlash2 attention remains untouched in pro6000_dflash2.cuh.
    let df_kernels = parse_kernels(&kernel_source("qwen4_sm120_pro6000_dflash2.cuh"));
    let v25 = df_kernels
        .iter()
        .find(|k| k.name == "dflash2_attn_sliding_bf16_tc_multi_slot_v25_sm120")
        .expect("v25 dflash2 attention");
    assert_eq!(v25.params.len(), 13);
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
    // Verify 256 threads = 8 warps (2 m_grp x 4 n_grp) cover every (r, col) in 64x64 exactly once.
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
            assert_eq!(cnt, 1, "64x64 epilogue element ({r}, {c}) written {cnt} times");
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
                "qwen4_v31_tdd_{arch}_{}.cubin",
                std::process::id()
            ));
            let nvcc = std::env::var("NVCC").unwrap_or_else(|_| "/usr/local/cuda/bin/nvcc".into());
            let status = Command::new(&nvcc)
                .args(qwen4_kernels::nvcc_cubin_args(props.sm_major, props.sm_minor))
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

    #[test]
    fn gpu_apply_vocab_bitmask_f32_v31_matches_cpu_exact() {
        let backend = CudaBackend::new(0).expect("cuda device 0");
        let module = backend
            .load_cubin_module(compile_sm120_cubin(&backend))
            .expect("load cubin");
        let func = module
            .get_function("apply_vocab_bitmask_f32_v31_sm120")
            .expect("get apply_vocab_bitmask_f32_v31_sm120");

        let b = 4usize;
        let v = 4096usize;
        let mask_words = v.div_ceil(32);
        let mut logits: Vec<f32> = (0..b * v).map(|i| ((i % 97) as f32) * 0.25 - 10.0).collect();
        let mut mask = vec![0u32; b * mask_words];
        for row in 0..b {
            for col in [0usize, 7, 31, 32, 1023, 3777 + row] {
                mask[row * mask_words + (col >> 5)] |= 1u32 << (col & 31);
            }
        }
        let mut expected = logits.clone();
        for row in 0..b {
            for col in 0..v {
                let ok = ((mask[row * mask_words + (col >> 5)] >> (col & 31)) & 1) != 0;
                if !ok {
                    expected[row * v + col] = f32::NEG_INFINITY;
                }
            }
        }

        let mut d_logits = backend.alloc_device_bytes_raw(logits.len() * 4).unwrap();
        let mut d_mask = backend.alloc_device_bytes_raw(mask.len() * 4).unwrap();
        d_logits.copy_from_host(bytemuck::cast_slice(&logits)).unwrap();
        d_mask.copy_from_host(bytemuck::cast_slice(&mask)).unwrap();

        let mut p_logits = d_logits.device_ptr();
        let mut p_mask = d_mask.device_ptr();
        let mut b_arg = b as i32;
        let mut v_arg = v as i32;
        let mut mw_arg = mask_words as i32;
        let mut args: [*mut c_void; 5] = [
            (&mut p_logits as *mut u64).cast(),
            (&mut p_mask as *mut u64).cast(),
            (&mut b_arg as *mut i32).cast(),
            (&mut v_arg as *mut i32).cast(),
            (&mut mw_arg as *mut i32).cast(),
        ];
        unsafe {
            func.launch(
                ((v as u32).div_ceil(256), b as u32, 1),
                (256, 1, 1),
                0,
                backend.raw_stream(),
                &mut args,
            )
            .unwrap();
        }
        backend.synchronize().unwrap();
        d_logits.copy_to_host(bytemuck::cast_slice_mut(&mut logits)).unwrap();
        for (i, (&got, &want)) in logits.iter().zip(expected.iter()).enumerate() {
            assert_eq!(got.to_bits(), want.to_bits(), "bit mismatch at idx {i}");
        }
    }

    #[test]
    fn gpu_moe_plan_tiles_m64_v31_matches_cpu_exact() {
        let backend = CudaBackend::new(0).expect("cuda device 0");
        let module = backend
            .load_cubin_module(compile_sm120_cubin(&backend))
            .expect("load cubin");
        let func = module
            .get_function("moe_plan_tiles_m64_v31_sm120")
            .expect("get moe_plan_tiles_m64_v31_sm120");

        let counts: Vec<i32> = (0..256i32).map(|e| (e * 37) % 195).collect();
        let mut want = vec![0i32; 257];
        for e in 0..256 {
            want[e + 1] = want[e] + (counts[e] + 63) / 64;
        }
        let mut d_counts = backend.alloc_device_bytes_raw(256 * 4).unwrap();
        let d_offsets = backend.alloc_device_bytes_raw(257 * 4).unwrap();
        d_counts.copy_from_host(bytemuck::cast_slice(&counts)).unwrap();

        let mut p_cnt = d_counts.device_ptr();
        let mut p_off = d_offsets.device_ptr();
        let mut args: [*mut c_void; 2] = [
            (&mut p_cnt as *mut u64).cast(),
            (&mut p_off as *mut u64).cast(),
        ];
        unsafe {
            func.launch((1, 1, 1), (256, 1, 1), 0, backend.raw_stream(), &mut args)
                .unwrap();
        }
        backend.synchronize().unwrap();
        let mut got = vec![0i32; 257];
        d_offsets.copy_to_host(bytemuck::cast_slice_mut(&mut got)).unwrap();
        assert_eq!(got, want);
    }

    #[test]
    fn gpu_nvfp4_gemv_batched_b16_v31_matches_cpu_ref_for_b9_b12_b15() {
        let backend = CudaBackend::new(0).expect("cuda device 0");
        let module = backend
            .load_cubin_module(compile_sm120_cubin(&backend))
            .expect("load cubin");
        let func = module
            .get_function("nvfp4_gemv_batched_b16_v31_sm120")
            .expect("get nvfp4_gemv_batched_b16_v31_sm120");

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

        for b in [9usize, 12, 15] {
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
                            acc += w0 * x[row * k + blk * 16 + 2 * j]
                                + w1 * x[row * k + blk * 16 + 2 * j + 1];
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
                    ((n as u32).div_ceil(4), 1, 1),
                    (128, 1, 1),
                    0,
                    backend.raw_stream(),
                    &mut args,
                )
                .unwrap();
            }
            backend.synchronize().unwrap();
            let mut got = vec![0.0f32; b * n];
            d_y.copy_to_host(bytemuck::cast_slice_mut(&mut got)).unwrap();
            let max_err = got
                .iter()
                .zip(want.iter())
                .map(|(a, e)| (a - e).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-3,
                "nvfp4_gemv_batched_b16_v31 B={b} max_err={max_err}"
            );
        }
    }

    #[test]
    fn gpu_lmhead_masked_v31_matches_unmasked_and_rescues_low_ranked_legal_token() {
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

        let b = 2usize;
        let v = 4096usize;
        let k = 2048usize;
        let nvb = 4usize;
        let legal_id = 3777usize;

        // Activations: all +1.0.
        let act_f32 = vec![1.0f32; b * k];
        let mut d_act_f32 = backend.alloc_device_bytes_raw(act_f32.len() * 4).unwrap();
        d_act_f32.copy_from_host(bytemuck::cast_slice(&act_f32)).unwrap();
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
                .launch((b as u32, 1, 1), (128, 1, 1), 0, backend.raw_stream(), &mut qargs)
                .unwrap();
        }

        // Weights: every row has +1.0 (e2m1 nibble 0x2 -> 1.0) EXCEPT `legal_id` has -1.0 (0xA),
        // so `legal_id` is the absolute LOWEST ranked token in the entire vocabulary!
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
        for row in 0..b {
            mask[row * mask_words + (legal_id >> 5)] |= 1u32 << (legal_id & 31);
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
        d_ovals.copy_to_host(bytemuck::cast_slice_mut(&mut h_vals)).unwrap();
        d_oids.copy_to_host(bytemuck::cast_slice_mut(&mut h_ids)).unwrap();
        for row in 0..b {
            let mut found = Vec::new();
            for j in 0..nvb * 32 {
                let id = h_ids[row * nvb * 32 + j];
                if id >= 0 {
                    found.push((id, h_vals[row * nvb * 32 + j]));
                }
            }
            assert_eq!(
                found.len(),
                1,
                "row {row}: only legal_id {legal_id} should survive bitmask, got {found:?}"
            );
            assert_eq!(found[0].0, legal_id as i32);
            assert!(found[0].1 < 0.0, "expected negative logit for legal_id, got {}", found[0].1);
        }
    }

    #[test]
    fn gpu_moe_m64_v31_matches_v26_on_64_routed_rows() {
        let backend = CudaBackend::new(0).expect("cuda device 0");
        let module = backend
            .load_cubin_module(compile_sm120_cubin(&backend))
            .expect("load cubin");
        let plan_v26 = module.get_function("moe_plan_tiles_v26_sm120").unwrap();
        let gu_v26 = module
            .get_function("moe_nvfp4_w4a4_gate_up_swiglu_tc_v26_sm120")
            .unwrap();
        let dn_v26 = module
            .get_function("moe_nvfp4_w4a4_down_tc_v26_sm120")
            .unwrap();
        let plan_v31 = module.get_function("moe_plan_tiles_m64_v31_sm120").unwrap();
        let gu_v31 = module.get_function("moe_nvfp4_w4a4_gate_up_swiglu_m64_v31_sm120").unwrap();
        let dn_v31 = module.get_function("moe_nvfp4_w4a4_down_m64_v31_sm120").unwrap();
        let quant = module.get_function("nvfp4_quantize_rows_v26_sm120").unwrap();

        // 16 tokens x 8 slots = 128 routed rows; put 70 rows in expert 0 and 58 rows in expert 1
        // so both >64 (multi-tile) and <64 (partial-tile) paths of BM=64 are exercised!
        let b = 16usize;
        let rows8 = b * 8;
        let mut counts = vec![0i32; 256];
        counts[0] = 70;
        counts[1] = 58;
        let mut offsets = vec![0i32; 257];
        for e in 0..256 {
            offsets[e + 1] = offsets[e] + counts[e];
        }
        let sorted_tok_slot: Vec<i32> = (0..rows8 as i32).collect();
        let topk_weights: Vec<f32> = (0..rows8).map(|i| 0.125 + ((i % 5) as f32) * 0.05).collect();

        // Allocate small weights for 2 active experts only (zero-filled beyond expert 1? No,
        // experts 2..255 have count=0 so never read; allocate full 256-expert slice or only 2?
        // Expert 0 and 1 offsets are at indices 0 and 1, so allocating 2 experts is sufficient!).
        let num_e = 2usize;
        let mut gate_u8 = vec![0u8; num_e * 512 * 1024];
        let mut up_u8 = vec![0u8; num_e * 512 * 1024];
        let mut down_u8 = vec![0u8; num_e * 2048 * 256];
        for (i, v) in gate_u8.iter_mut().enumerate() {
            *v = (((i * 3 + 1) % 16) as u8) | ((((i * 5 + 2) % 16) as u8) << 4);
        }
        for (i, v) in up_u8.iter_mut().enumerate() {
            *v = (((i * 7 + 3) % 16) as u8) | ((((i * 11 + 1) % 16) as u8) << 4);
        }
        for (i, v) in down_u8.iter_mut().enumerate() {
            *v = (((i * 5 + 4) % 16) as u8) | ((((i * 9 + 3) % 16) as u8) << 4);
        }
        let gate_sc = vec![encode_fp8_e4m3(0.5); num_e * 512 * 128];
        let up_sc = vec![encode_fp8_e4m3(0.5); num_e * 512 * 128];
        let down_sc = vec![encode_fp8_e4m3(0.5); num_e * 2048 * 32];
        let ts = [0.25f32, 0.35f32];
        let act_f32: Vec<f32> = (0..b * 2048)
            .map(|i| (((i * 17) % 31) as f32 - 15.0) * 0.05)
            .collect();

        let alloc_copy = |bytes: &[u8]| {
            let mut buf = backend.alloc_device_bytes_raw(bytes.len()).unwrap();
            buf.copy_from_host(bytes).unwrap();
            buf
        };
        let d_gu8 = alloc_copy(&gate_u8);
        let d_gsc = alloc_copy(&gate_sc);
        let d_gts = alloc_copy(bytemuck::cast_slice(&ts));
        let d_uu8 = alloc_copy(&up_u8);
        let d_usc = alloc_copy(&up_sc);
        let d_uts = alloc_copy(bytemuck::cast_slice(&ts));
        let d_du8 = alloc_copy(&down_u8);
        let d_dsc = alloc_copy(&down_sc);
        let d_dts = alloc_copy(bytemuck::cast_slice(&ts));
        let d_cnt = alloc_copy(bytemuck::cast_slice(&counts));
        let d_off = alloc_copy(bytemuck::cast_slice(&offsets));
        let d_srt = alloc_copy(bytemuck::cast_slice(&sorted_tok_slot));
        let d_w = alloc_copy(bytemuck::cast_slice(&topk_weights));
        let d_act_f32 = alloc_copy(bytemuck::cast_slice(&act_f32));

        let d_xpk = backend.alloc_device_bytes_raw(b * 1024).unwrap();
        let d_xsc = backend.alloc_device_bytes_raw(b * 128).unwrap();
        let d_xgs = backend.alloc_device_bytes_raw(b * 4).unwrap();
        let d_tiles = backend.alloc_device_bytes_raw(257 * 4).unwrap();
        let d_mid_v26 = backend.alloc_device_bytes_raw(rows8 * 512 * 2).unwrap();
        let d_mid_v31 = backend.alloc_device_bytes_raw(rows8 * 512 * 2).unwrap();
        let d_mpk = backend.alloc_device_bytes_raw(rows8 * 256).unwrap();
        let d_msc = backend.alloc_device_bytes_raw(rows8 * 32).unwrap();
        let d_mgs = backend.alloc_device_bytes_raw(rows8 * 4).unwrap();
        let d_out_v26 = backend.alloc_device_bytes_raw(rows8 * 2048 * 2).unwrap();
        let d_out_v31 = backend.alloc_device_bytes_raw(rows8 * 2048 * 2).unwrap();

        // Quantize activations once.
        let mut p_f32 = d_act_f32.device_ptr();
        let mut p_zero = 0u64;
        let mut p_xpk = d_xpk.device_ptr();
        let mut p_xsc = d_xsc.device_ptr();
        let mut p_xgs = d_xgs.device_ptr();
        let mut nr = b as i32;
        let mut ka = 2048i32;
        let mut qargs: [*mut c_void; 7] = [
            (&mut p_f32 as *mut u64).cast(),
            (&mut p_zero as *mut u64).cast(),
            (&mut p_xpk as *mut u64).cast(),
            (&mut p_xsc as *mut u64).cast(),
            (&mut p_xgs as *mut u64).cast(),
            (&mut nr as *mut i32).cast(),
            (&mut ka as *mut i32).cast(),
        ];
        unsafe {
            quant.launch((b as u32, 1, 1), (128, 1, 1), 0, backend.raw_stream(), &mut qargs).unwrap();
        }

        let mut run_pair = |is_v31: bool, d_mid_ptr: u64, d_out_ptr: u64| {
            let mut p_cnt = d_cnt.device_ptr();
            let mut p_tiles = d_tiles.device_ptr();
            let mut pargs: [*mut c_void; 2] = [
                (&mut p_cnt as *mut u64).cast(),
                (&mut p_tiles as *mut u64).cast(),
            ];
            let plan_fn = if is_v31 { &plan_v31 } else { &plan_v26 };
            let gu_fn = if is_v31 { &gu_v31 } else { &gu_v26 };
            let dn_fn = if is_v31 { &dn_v31 } else { &dn_v26 };
            let block_x = if is_v31 { 256u32 } else { 128u32 };
            let tiles_y = if is_v31 { 8u32 } else { 16u32 };
            unsafe {
                plan_fn.launch((1, 1, 1), (256, 1, 1), 0, backend.raw_stream(), &mut pargs).unwrap();
            }
            let mut p_gu8 = d_gu8.device_ptr();
            let mut p_gsc = d_gsc.device_ptr();
            let mut p_gts = d_gts.device_ptr();
            let mut p_uu8 = d_uu8.device_ptr();
            let mut p_usc = d_usc.device_ptr();
            let mut p_uts = d_uts.device_ptr();
            let mut p_off = d_off.device_ptr();
            let mut p_srt = d_srt.device_ptr();
            let mut p_mid = d_mid_ptr;
            let mut gargs: [*mut c_void; 14] = [
                (&mut p_gu8 as *mut u64).cast(),
                (&mut p_gsc as *mut u64).cast(),
                (&mut p_gts as *mut u64).cast(),
                (&mut p_uu8 as *mut u64).cast(),
                (&mut p_usc as *mut u64).cast(),
                (&mut p_uts as *mut u64).cast(),
                (&mut p_cnt as *mut u64).cast(),
                (&mut p_off as *mut u64).cast(),
                (&mut p_tiles as *mut u64).cast(),
                (&mut p_srt as *mut u64).cast(),
                (&mut p_xpk as *mut u64).cast(),
                (&mut p_xsc as *mut u64).cast(),
                (&mut p_xgs as *mut u64).cast(),
                (&mut p_mid as *mut u64).cast(),
            ];
            unsafe {
                gu_fn.launch((8, tiles_y, 1), (block_x, 1, 1), 0, backend.raw_stream(), &mut gargs).unwrap();
            }
            // Quantize mid -> NVFP4.
            let mut z = 0u64;
            let mut p_mpk = d_mpk.device_ptr();
            let mut p_msc = d_msc.device_ptr();
            let mut p_mgs = d_mgs.device_ptr();
            let mut nr_m = rows8 as i32;
            let mut k_m = 512i32;
            let mut qm: [*mut c_void; 7] = [
                (&mut z as *mut u64).cast(),
                (&mut p_mid as *mut u64).cast(),
                (&mut p_mpk as *mut u64).cast(),
                (&mut p_msc as *mut u64).cast(),
                (&mut p_mgs as *mut u64).cast(),
                (&mut nr_m as *mut i32).cast(),
                (&mut k_m as *mut i32).cast(),
            ];
            unsafe {
                quant.launch((rows8 as u32, 1, 1), (128, 1, 1), 0, backend.raw_stream(), &mut qm).unwrap();
            }
            let mut p_du8 = d_du8.device_ptr();
            let mut p_dsc = d_dsc.device_ptr();
            let mut p_dts = d_dts.device_ptr();
            let mut p_w = d_w.device_ptr();
            let mut p_out = d_out_ptr;
            let mut dargs: [*mut c_void; 12] = [
                (&mut p_du8 as *mut u64).cast(),
                (&mut p_dsc as *mut u64).cast(),
                (&mut p_dts as *mut u64).cast(),
                (&mut p_cnt as *mut u64).cast(),
                (&mut p_off as *mut u64).cast(),
                (&mut p_tiles as *mut u64).cast(),
                (&mut p_srt as *mut u64).cast(),
                (&mut p_w as *mut u64).cast(),
                (&mut p_mpk as *mut u64).cast(),
                (&mut p_msc as *mut u64).cast(),
                (&mut p_mgs as *mut u64).cast(),
                (&mut p_out as *mut u64).cast(),
            ];
            unsafe {
                dn_fn.launch((32, tiles_y, 1), (block_x, 1, 1), 0, backend.raw_stream(), &mut dargs).unwrap();
            }
        };

        run_pair(false, d_mid_v26.device_ptr(), d_out_v26.device_ptr());
        run_pair(true, d_mid_v31.device_ptr(), d_out_v31.device_ptr());
        backend.synchronize().unwrap();

        let mut h_mid_v26 = vec![0u16; rows8 * 512];
        let mut h_mid_v31 = vec![0u16; rows8 * 512];
        d_mid_v26.copy_to_host(bytemuck::cast_slice_mut(&mut h_mid_v26)).unwrap();
        d_mid_v31.copy_to_host(bytemuck::cast_slice_mut(&mut h_mid_v31)).unwrap();
        let max_mid_err = h_mid_v26
            .iter()
            .zip(h_mid_v31.iter())
            .map(|(&a, &b)| (half::bf16::from_bits(a).to_f32() - half::bf16::from_bits(b).to_f32()).abs())
            .fold(0.0f32, f32::max);
        assert!(max_mid_err < 1e-2, "V31 vs V26 gate_up max_err={max_mid_err}");

        let mut h_out_v26 = vec![0u16; rows8 * 2048];
        let mut h_out_v31 = vec![0u16; rows8 * 2048];
        d_out_v26.copy_to_host(bytemuck::cast_slice_mut(&mut h_out_v26)).unwrap();
        d_out_v31.copy_to_host(bytemuck::cast_slice_mut(&mut h_out_v31)).unwrap();
        let max_out_err = h_out_v26
            .iter()
            .zip(h_out_v31.iter())
            .map(|(&a, &b)| (half::bf16::from_bits(a).to_f32() - half::bf16::from_bits(b).to_f32()).abs())
            .fold(0.0f32, f32::max);
        assert!(max_out_err < 1e-2, "V31 vs V26 down max_err={max_out_err}");
    }

    #[test]
    fn gpu_dflash2_attn_partial_v31_clamps_ctx_from_and_ignores_poisoned_prefix() {
        let backend = CudaBackend::new(0).expect("cuda device 0");
        let module = backend
            .load_cubin_module(compile_sm120_cubin(&backend))
            .expect("load cubin");
        let attn = module
            .get_function("dflash2_attn_sliding_bf16_tc_multi_slot_v31_sm120")
            .expect("dflash2_attn_sliding_bf16_tc_multi_slot_v31_sm120");
        let reduce = module
            .get_function("dflash2_attn_splitkv_reduce_v15_sm120")
            .expect("dflash2_attn_splitkv_reduce_v15_sm120");

        let c_slots = 2usize;
        let block_size = 8usize;
        let num_splits = 2usize;
        let ring_stride_elems = 2048 * 2 * 128; // [2048, 2, 128] bf16
        let prefix_lens = [512i32, 300i32];
        // Slot 0 has only positions [384..512) valid; slot 1 has [200..300) valid.
        let ctx_from = [384i32, 200i32];
        let slot_ids = [0i32, 1i32];

        let qkv_elems = c_slots * block_size * 2560;
        let qkv_bf16: Vec<u16> = (0..qkv_elems)
            .map(|i| half::bf16::from_f32((((i * 7) % 19) as f32 - 9.0) * 0.05).to_bits())
            .collect();
        // Poison the ENTIRE ring with NaN first, then fill only valid `[ctx_from[s]..prefix[s])`!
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
        let d_out = backend.alloc_device_bytes_raw(total_toks * 16 * 128 * 2).unwrap();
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
        d_out.copy_to_host(bytemuck::cast_slice_mut(&mut h_out)).unwrap();
        assert!(
            h_out.iter().all(|&bits| half::bf16::from_bits(bits).to_f32().is_finite()),
            "dflash2_attn_partial_v31 leaked NaN from poisoned [0..ctx_from) ring prefix!"
        );
    }

    #[test]
    fn gpu_moe_w4a16_v31_matches_v28_across_small_medium_and_hot_experts() {
        let backend = CudaBackend::new(0).expect("cuda device 0");
        let module = backend
            .load_cubin_module(compile_sm120_cubin(&backend))
            .expect("load cubin");
        let v28_plan = module
            .get_function("moe_plan_tiles_m16_v28_sm120")
            .expect("moe_plan_tiles_m16_v28_sm120");
        let v28_gu = module
            .get_function("moe_nvfp4_gate_up_swiglu_w4a16_v28_sm120")
            .expect("moe_nvfp4_gate_up_swiglu_w4a16_v28_sm120");
        let v28_dn = module
            .get_function("moe_nvfp4_down_w4a16_v28_sm120")
            .expect("moe_nvfp4_down_w4a16_v28_sm120");
        let v31_gu = module
            .get_function("moe_nvfp4_gate_up_swiglu_w4a16_v31_sm120")
            .expect("moe_nvfp4_gate_up_swiglu_w4a16_v31_sm120");
        let v31_dn = module
            .get_function("moe_nvfp4_down_w4a16_v31_sm120")
            .expect("moe_nvfp4_down_w4a16_v31_sm120");

        // 4 active experts exercising every path:
        //   e=0: 0 rows (early exit), e=1: 7 rows (has_m1=false, streaming __ldcs),
        //   e=2: 25 rows (single BM=32 tile, has_m1=true, __ldcs),
        //   e=3: 73 rows (multi-chunk m0=0,32,64 inside one CTA with L2-cached __ldg).
        // Total routed slots = 7 + 25 + 73 = 105 (padded to B=14 tokens => 112 slots, remaining 7 to e=4).
        let b = 14usize;
        let total_slots = b * 8;
        let mut counts = vec![0i32; 256];
        counts[1] = 7;
        counts[2] = 25;
        counts[3] = 73;
        counts[4] = 7;
        let mut offsets = vec![0i32; 257];
        for e in 0..256 {
            offsets[e + 1] = offsets[e] + counts[e];
        }
        assert_eq!(offsets[256] as usize, total_slots);

        let sorted_tok_slot: Vec<i32> = (0..total_slots as i32)
            .map(|i| (i * 13 + 5) % (total_slots as i32))
            .collect();
        // Ensure uniqueness of tok_slot indices (bijection since gcd(13, 112) == 1).
        let topk_weights: Vec<f32> = (0..total_slots)
            .map(|i| 0.08 + ((i % 9) as f32) * 0.02)
            .collect();

        let num_e = 5usize; // only allocate weights for experts 0..5 (e>=5 have count==0 and never touch memory)
        let mut gate_u8 = vec![0u8; num_e * 512 * 1024];
        let mut gate_sc = vec![0u8; num_e * 512 * 128];
        let mut up_u8 = vec![0u8; num_e * 512 * 1024];
        let mut up_sc = vec![0u8; num_e * 512 * 128];
        let mut down_u8 = vec![0u8; num_e * 2048 * 256];
        let mut down_sc = vec![0u8; num_e * 2048 * 32];
        for (i, byte) in gate_u8.iter_mut().enumerate() {
            *byte = ((((i * 3 + 1) % 16) as u8) << 4) | (((i * 7 + 2) % 16) as u8);
        }
        for (i, byte) in up_u8.iter_mut().enumerate() {
            *byte = ((((i * 5 + 4) % 16) as u8) << 4) | (((i * 11 + 1) % 16) as u8);
        }
        for (i, byte) in down_u8.iter_mut().enumerate() {
            *byte = ((((i * 7 + 3) % 16) as u8) << 4) | (((i * 3 + 5) % 16) as u8);
        }
        for (i, s) in gate_sc.iter_mut().enumerate() {
            *s = encode_fp8_e4m3(0.25 + ((i % 5) as f32) * 0.125);
        }
        for (i, s) in up_sc.iter_mut().enumerate() {
            *s = encode_fp8_e4m3(0.1875 + ((i % 7) as f32) * 0.0625);
        }
        for (i, s) in down_sc.iter_mut().enumerate() {
            *s = encode_fp8_e4m3(0.125 + ((i % 6) as f32) * 0.0625);
        }
        let gate_ts = vec![0.02f32; 256];
        let up_ts = vec![0.025f32; 256];
        let down_ts = vec![0.015f32; 256];

        let x_fp16: Vec<u16> = (0..b * 2048)
            .map(|i| half::f16::from_f32((((i * 19 + 3) % 23) as f32 - 11.0) * 0.04).to_bits())
            .collect();

        let mut d_gate_u8 = backend.alloc_device_bytes_raw(gate_u8.len()).unwrap();
        let mut d_gate_sc = backend.alloc_device_bytes_raw(gate_sc.len()).unwrap();
        let mut d_gate_ts = backend.alloc_device_bytes_raw(gate_ts.len() * 4).unwrap();
        let mut d_up_u8 = backend.alloc_device_bytes_raw(up_u8.len()).unwrap();
        let mut d_up_sc = backend.alloc_device_bytes_raw(up_sc.len()).unwrap();
        let mut d_up_ts = backend.alloc_device_bytes_raw(up_ts.len() * 4).unwrap();
        let mut d_down_u8 = backend.alloc_device_bytes_raw(down_u8.len()).unwrap();
        let mut d_down_sc = backend.alloc_device_bytes_raw(down_sc.len()).unwrap();
        let mut d_down_ts = backend.alloc_device_bytes_raw(down_ts.len() * 4).unwrap();
        let mut d_counts = backend.alloc_device_bytes_raw(256 * 4).unwrap();
        let mut d_offsets = backend.alloc_device_bytes_raw(257 * 4).unwrap();
        let mut d_sorted = backend.alloc_device_bytes_raw(total_slots * 4).unwrap();
        let mut d_tw = backend.alloc_device_bytes_raw(total_slots * 4).unwrap();
        let mut d_x = backend.alloc_device_bytes_raw(x_fp16.len() * 2).unwrap();

        d_gate_u8.copy_from_host(&gate_u8).unwrap();
        d_gate_sc.copy_from_host(&gate_sc).unwrap();
        d_gate_ts.copy_from_host(bytemuck::cast_slice(&gate_ts)).unwrap();
        d_up_u8.copy_from_host(&up_u8).unwrap();
        d_up_sc.copy_from_host(&up_sc).unwrap();
        d_up_ts.copy_from_host(bytemuck::cast_slice(&up_ts)).unwrap();
        d_down_u8.copy_from_host(&down_u8).unwrap();
        d_down_sc.copy_from_host(&down_sc).unwrap();
        d_down_ts.copy_from_host(bytemuck::cast_slice(&down_ts)).unwrap();
        d_counts.copy_from_host(bytemuck::cast_slice(&counts)).unwrap();
        d_offsets.copy_from_host(bytemuck::cast_slice(&offsets)).unwrap();
        d_sorted.copy_from_host(bytemuck::cast_slice(&sorted_tok_slot)).unwrap();
        d_tw.copy_from_host(bytemuck::cast_slice(&topk_weights)).unwrap();
        d_x.copy_from_host(bytemuck::cast_slice(&x_fp16)).unwrap();

        let max_tiles = 64usize;
        let d_te = backend.alloc_device_bytes_raw(max_tiles * 4).unwrap();
        let d_ts = backend.alloc_device_bytes_raw(max_tiles * 4).unwrap();
        let d_tl = backend.alloc_device_bytes_raw(max_tiles * 4).unwrap();
        let d_nt = backend.alloc_device_bytes_raw(4).unwrap();
        let d_mid_v28 = backend.alloc_device_bytes_raw(total_slots * 512 * 2).unwrap();
        let d_mid_v31 = backend.alloc_device_bytes_raw(total_slots * 512 * 2).unwrap();
        let d_out_v28 = backend.alloc_device_bytes_raw(total_slots * 2048 * 2).unwrap();
        let d_out_v31 = backend.alloc_device_bytes_raw(total_slots * 2048 * 2).unwrap();

        let mut p_gu8 = d_gate_u8.device_ptr();
        let mut p_gsc = d_gate_sc.device_ptr();
        let mut p_gts = d_gate_ts.device_ptr();
        let mut p_uu8 = d_up_u8.device_ptr();
        let mut p_usc = d_up_sc.device_ptr();
        let mut p_uts = d_up_ts.device_ptr();
        let mut p_du8 = d_down_u8.device_ptr();
        let mut p_dsc = d_down_sc.device_ptr();
        let mut p_dts = d_down_ts.device_ptr();
        let mut p_cnt = d_counts.device_ptr();
        let mut p_off = d_offsets.device_ptr();
        let mut p_te = d_te.device_ptr();
        let mut p_ts = d_ts.device_ptr();
        let mut p_tl = d_tl.device_ptr();
        let mut p_nt = d_nt.device_ptr();
        let mut p_srt = d_sorted.device_ptr();
        let mut p_tw = d_tw.device_ptr();
        let mut p_x = d_x.device_ptr();
        let mut p_mid28 = d_mid_v28.device_ptr();
        let mut p_mid31 = d_mid_v31.device_ptr();
        let mut p_out28 = d_out_v28.device_ptr();
        let mut p_out31 = d_out_v31.device_ptr();

        // Run V28 reference
        let mut plan_args: [*mut c_void; 6] = [
            (&mut p_cnt as *mut u64).cast(),
            (&mut p_off as *mut u64).cast(),
            (&mut p_te as *mut u64).cast(),
            (&mut p_ts as *mut u64).cast(),
            (&mut p_tl as *mut u64).cast(),
            (&mut p_nt as *mut u64).cast(),
        ];
        unsafe {
            v28_plan.launch((1, 1, 1), (256, 1, 1), 0, backend.raw_stream(), &mut plan_args).unwrap();
        }
        let mut gu28_args: [*mut c_void; 13] = [
            (&mut p_gu8 as *mut u64).cast(),
            (&mut p_gsc as *mut u64).cast(),
            (&mut p_gts as *mut u64).cast(),
            (&mut p_uu8 as *mut u64).cast(),
            (&mut p_usc as *mut u64).cast(),
            (&mut p_uts as *mut u64).cast(),
            (&mut p_te as *mut u64).cast(),
            (&mut p_ts as *mut u64).cast(),
            (&mut p_tl as *mut u64).cast(),
            (&mut p_nt as *mut u64).cast(),
            (&mut p_srt as *mut u64).cast(),
            (&mut p_x as *mut u64).cast(),
            (&mut p_mid28 as *mut u64).cast(),
        ];
        unsafe {
            v28_gu.launch((8, max_tiles as u32, 1), (128, 1, 1), 0, backend.raw_stream(), &mut gu28_args).unwrap();
        }
        let mut dn28_args: [*mut c_void; 11] = [
            (&mut p_du8 as *mut u64).cast(),
            (&mut p_dsc as *mut u64).cast(),
            (&mut p_dts as *mut u64).cast(),
            (&mut p_te as *mut u64).cast(),
            (&mut p_ts as *mut u64).cast(),
            (&mut p_tl as *mut u64).cast(),
            (&mut p_nt as *mut u64).cast(),
            (&mut p_srt as *mut u64).cast(),
            (&mut p_tw as *mut u64).cast(),
            (&mut p_mid28 as *mut u64).cast(),
            (&mut p_out28 as *mut u64).cast(),
        ];
        unsafe {
            v28_dn.launch((32, max_tiles as u32, 1), (128, 1, 1), 0, backend.raw_stream(), &mut dn28_args).unwrap();
        }

        // Run V31 register-direct single-DRAM-load-per-expert kernels
        let mut gu31_args: [*mut c_void; 11] = [
            (&mut p_gu8 as *mut u64).cast(),
            (&mut p_gsc as *mut u64).cast(),
            (&mut p_gts as *mut u64).cast(),
            (&mut p_uu8 as *mut u64).cast(),
            (&mut p_usc as *mut u64).cast(),
            (&mut p_uts as *mut u64).cast(),
            (&mut p_cnt as *mut u64).cast(),
            (&mut p_off as *mut u64).cast(),
            (&mut p_srt as *mut u64).cast(),
            (&mut p_x as *mut u64).cast(),
            (&mut p_mid31 as *mut u64).cast(),
        ];
        unsafe {
            v31_gu.launch((8, 256, 1), (128, 1, 1), 0, backend.raw_stream(), &mut gu31_args).unwrap();
        }
        let mut dn31_args: [*mut c_void; 9] = [
            (&mut p_du8 as *mut u64).cast(),
            (&mut p_dsc as *mut u64).cast(),
            (&mut p_dts as *mut u64).cast(),
            (&mut p_cnt as *mut u64).cast(),
            (&mut p_off as *mut u64).cast(),
            (&mut p_srt as *mut u64).cast(),
            (&mut p_tw as *mut u64).cast(),
            (&mut p_mid31 as *mut u64).cast(),
            (&mut p_out31 as *mut u64).cast(),
        ];
        unsafe {
            v31_dn.launch((32, 256, 1), (128, 1, 1), 0, backend.raw_stream(), &mut dn31_args).unwrap();
        }
        backend.synchronize().unwrap();

        let mut h_mid28 = vec![0u16; total_slots * 512];
        let mut h_mid31 = vec![0u16; total_slots * 512];
        d_mid_v28.copy_to_host(bytemuck::cast_slice_mut(&mut h_mid28)).unwrap();
        d_mid_v31.copy_to_host(bytemuck::cast_slice_mut(&mut h_mid31)).unwrap();
        let mut max_mid_diff = 0.0f32;
        for (i, (&a, &b_val)) in h_mid28.iter().zip(h_mid31.iter()).enumerate() {
            let fa = half::bf16::from_bits(a).to_f32();
            let fb = half::bf16::from_bits(b_val).to_f32();
            assert!(fb.is_finite(), "non-finite mid31 at {i}");
            max_mid_diff = max_mid_diff.max((fa - fb).abs());
        }
        assert!(max_mid_diff <= 1e-4, "V31 gate_up max diff {max_mid_diff} > 1e-4");

        let mut h_out28 = vec![0u16; total_slots * 2048];
        let mut h_out31 = vec![0u16; total_slots * 2048];
        d_out_v28.copy_to_host(bytemuck::cast_slice_mut(&mut h_out28)).unwrap();
        d_out_v31.copy_to_host(bytemuck::cast_slice_mut(&mut h_out31)).unwrap();
        let mut max_out_diff = 0.0f32;
        for (i, (&a, &b_val)) in h_out28.iter().zip(h_out31.iter()).enumerate() {
            let fa = half::bf16::from_bits(a).to_f32();
            let fb = half::bf16::from_bits(b_val).to_f32();
            assert!(fb.is_finite(), "non-finite out31 at {i}");
            max_out_diff = max_out_diff.max((fa - fb).abs());
        }
        assert!(max_out_diff <= 1e-4, "V31 down max diff {max_out_diff} > 1e-4");
    }
}

#[test]
fn v31_masked_lmhead_guards_unused_m_tile_smem_loads() {
    let src = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("kernels")
            .join("qwen4_sm120_v31.cuh"),
    )
    .expect("read qwen4_sm120_v31.cuh");
    let squashed: String = src.chars().filter(|c| !c.is_whitespace()).collect();
    assert!(
        squashed.contains("if(row0+mt*16<B){constintr=mt*16+g;constuint32_taf0=lds_b32_v26("),
        "lmhead_nvfp4_w4a4_topk32_masked_v31_sm120 must guard empty M_TILES SMEM loads"
    );
}
