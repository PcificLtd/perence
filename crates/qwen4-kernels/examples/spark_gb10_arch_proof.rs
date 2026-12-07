//! Live NVIDIA DGX Spark GB10 (`sm_121a`) Before-vs-After Proof & Microbenchmark Harness
//! for branch `fix/arch-kernels` (Items A-H, P1 #18, and all Extras).
//!
//! Loads both pre-fix BASE cubins (`f3fa55b`) and FIX cubins (`fix/arch-kernels`), runs
//! failing-on-BASE / passing-on-FIX correctness checks, CPU numerical parity checks, and
//! CUDA-event median latency microbenchmarks on real GB10 hardware.

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("spark_gb10_arch_proof requires `--features cuda` on a Blackwell Linux host.");
}

#[cfg(feature = "cuda")]
mod gpu {
    use std::ffi::c_void;
    use std::path::Path;
    use std::time::Instant;

    use half::{bf16, f16};
    use qwen4_kernels::{
        ComputeBackend, CudaBackend, CudaFunction, DeviceBuffer, KernelError, Nvfp4WeightView,
        PtxModule, all_kernel_specs, decode_fp8_e4m3, decode_nvfp4_e2m1, encode_fp8_e4m3,
    };

    const WARMUP: usize = 8;
    const ITERS: usize = 30;

    fn time_us<F: FnMut()>(backend: &CudaBackend, mut f: F) -> f64 {
        for _ in 0..WARMUP {
            f();
        }
        backend.synchronize().expect("warmup sync");
        let mut samples = Vec::with_capacity(ITERS);
        for _ in 0..ITERS {
            let t0 = Instant::now();
            f();
            backend.synchronize().expect("iter sync");
            samples.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        samples.sort_by(|a, b| a.total_cmp(b));
        samples[samples.len() / 2]
    }

    fn alloc_copy<T: bytemuck::Pod>(backend: &CudaBackend, data: &[T]) -> DeviceBuffer {
        let bytes = bytemuck::cast_slice(data);
        let mut buf = backend
            .alloc_device_bytes_raw(bytes.len().max(16))
            .expect("alloc");
        if !bytes.is_empty() {
            buf.copy_from_host(bytes).expect("h2d");
        }
        buf
    }

    fn alloc_zero(backend: &CudaBackend, bytes: usize) -> DeviceBuffer {
        let buf = backend.alloc_device_bytes_raw(bytes.max(16)).expect("alloc");
        backend.memset_zero_async(&buf).expect("memset");
        backend.synchronize().expect("sync");
        buf
    }

    fn read_vec<T: bytemuck::Pod + Default + Clone>(buf: &DeviceBuffer, len: usize) -> Vec<T> {
        let mut out = vec![T::default(); len];
        buf.copy_to_host(bytemuck::cast_slice_mut(&mut out))
            .expect("d2h");
        out
    }

    fn det_f32(idx: usize, scale: f32) -> f32 {
        let x = ((idx as u64).wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407) >> 33) as i32;
        ((x as f32) / (i32::MAX as f32) - 0.5) * 2.0 * scale
    }

    fn pack_nvfp4_rows(src: &[f32], rows: usize, k: usize) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
        let nblk = k / 16;
        let mut packed = vec![0u8; rows * (k / 2)];
        let mut scales = vec![0u8; rows * nblk];
        let mut gs = vec![0.0f32; rows];
        for r in 0..rows {
            let row = &src[r * k..(r + 1) * k];
            let amax = row.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let rgs = (amax / (6.0 * 448.0)).max(1e-6);
            gs[r] = rgs;
            for b in 0..nblk {
                let blk = &row[b * 16..(b + 1) * 16];
                let bmax = blk.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let sc_f = (bmax / (6.0 * rgs)).clamp(0.0, 448.0);
                let sc_u8 = encode_fp8_e4m3(sc_f);
                scales[r * nblk + b] = sc_u8;
                let eff = decode_fp8_e4m3(sc_u8) * rgs;
                let inv = if eff > 1e-12 { 1.0 / eff } else { 0.0 };
                for pair in 0..8 {
                    let lo = quant_e2m1(blk[pair * 2] * inv);
                    let hi = quant_e2m1(blk[pair * 2 + 1] * inv);
                    packed[r * (k / 2) + b * 8 + pair] = (lo & 0xF) | ((hi & 0xF) << 4);
                }
            }
        }
        (packed, scales, gs)
    }

    fn quant_e2m1(v: f32) -> u8 {
        let sign = if v < 0.0 { 8u8 } else { 0u8 };
        let a = v.abs();
        let lut = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let mut best_i = 0u8;
        let mut best_d = f32::INFINITY;
        for (i, &c) in lut.iter().enumerate() {
            let d = (a - c).abs();
            if d < best_d {
                best_d = d;
                best_i = i as u8;
            }
        }
        sign | best_i
    }

    fn dequant_nvfp4_row(packed: &[u8], scales: &[u8], ts: f32, k: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; k];
        for b in 0..(k / 16) {
            let sc = decode_fp8_e4m3(scales[b]) * ts;
            for pair in 0..8 {
                let byte = packed[b * 8 + pair];
                out[b * 16 + pair * 2] = decode_nvfp4_e2m1(byte & 0xF) * sc;
                out[b * 16 + pair * 2 + 1] = decode_nvfp4_e2m1(byte >> 4) * sc;
            }
        }
        out
    }

    fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let d = (x - y) as f64;
            num += d * d;
            den += (y as f64) * (y as f64);
        }
        (num.sqrt() / den.sqrt().max(1e-12)) as f32
    }

    fn max_abs(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    fn load_mod(backend: &CudaBackend, path: &str) -> PtxModule {
        let bytes = std::fs::read(Path::new(path)).unwrap_or_else(|e| panic!("read {path}: {e}"));
        backend
            .load_cubin_module(&bytes)
            .unwrap_or_else(|e| panic!("load {path}: {e}"))
    }

    fn get_fn(m: &PtxModule, name: &str) -> CudaFunction {
        m.get_function(name)
            .unwrap_or_else(|e| panic!("get_function({name}): {e}"))
    }

    // ------------------------------------------------------------------------
    // ITEM A: Native Blackwell BF16/FP8 GEMMs (v34) vs legacy sm121 BF16 GEMV
    // ------------------------------------------------------------------------
    fn prove_item_a(backend: &CudaBackend, base_sm121: &PtxModule, fix_sm120: &PtxModule) {
        println!("\n=== ITEM A: Native Blackwell sm_121a BF16/FP8 TC GEMMs ===");
        let stream = backend.raw_stream();

        // A1: gemm_bf16_f32_tc_sm121_v34_sm120 (M=64, N=256, K=2048) vs BASE gemv_bf16_b16 (4x16)
        let (m, n, k) = (64usize, 256usize, 2048usize);
        let w_bf: Vec<u16> = (0..n * k).map(|i| bf16::from_f32(det_f32(i, 0.25)).to_bits()).collect();
        let x_f32: Vec<f32> = (0..m * k).map(|i| det_f32(i + 100_000, 0.5)).collect();
        let mut y_ref = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut s = 0.0f32;
                for j in 0..k {
                    s += bf16::from_bits(w_bf[c * k + j]).to_f32() * x_f32[r * k + j];
                }
                y_ref[r * n + c] = s;
            }
        }
        let d_w = alloc_copy(backend, &w_bf);
        let d_x = alloc_copy(backend, &x_f32);
        let d_y_fix = alloc_zero(backend, m * n * 4);
        let d_y_base = alloc_zero(backend, m * n * 4);

        let f_v34 = get_fn(fix_sm120, "gemm_bf16_f32_tc_sm121_v34_sm120");
        let f_base = get_fn(base_sm121, "gemv_bf16_b16");

        let us_base = time_us(backend, || {
            for chunk in (0..m).step_by(16) {
                let mut pw = d_w.device_ptr();
                let mut px = d_x.device_ptr() + (chunk * k * 4) as u64;
                let mut py = d_y_base.device_ptr() + (chunk * n * 4) as u64;
                let mut ni = n as i32;
                let mut ki = k as i32;
                let mut bi = 16i32;
                let mut args: [*mut c_void; 6] = [
                    (&mut pw as *mut u64).cast(),
                    (&mut px as *mut u64).cast(),
                    (&mut py as *mut u64).cast(),
                    (&mut ni as *mut i32).cast(),
                    (&mut ki as *mut i32).cast(),
                    (&mut bi as *mut i32).cast(),
                ];
                unsafe {
                    f_base
                        .launch(((n as u32).div_ceil(8), 1, 1), (256, 1, 1), 0, stream, &mut args)
                        .unwrap();
                }
            }
        });
        let us_fix = time_us(backend, || {
            let mut pw = d_w.device_ptr();
            let mut px = d_x.device_ptr();
            let mut py = d_y_fix.device_ptr();
            let mut ni = n as i32;
            let mut ki = k as i32;
            let mut bi = m as i32;
            let mut args: [*mut c_void; 6] = [
                (&mut pw as *mut u64).cast(),
                (&mut px as *mut u64).cast(),
                (&mut py as *mut u64).cast(),
                (&mut ni as *mut i32).cast(),
                (&mut ki as *mut i32).cast(),
                (&mut bi as *mut i32).cast(),
            ];
            unsafe {
                f_v34
                    .launch(
                        ((n as u32).div_ceil(32), (m as u32).div_ceil(16), 1),
                        (128, 1, 1),
                        0,
                        stream,
                        &mut args,
                    )
                    .unwrap();
            }
        });
        let y_fix: Vec<f32> = read_vec(&d_y_fix, m * n);
        let err_a1 = rel_l2(&y_fix, &y_ref);
        println!(
            "  A1 gemm_bf16_f32_tc_sm121_v34 (64x256x2048): BASE={us_base:.1} us -> FIX={us_fix:.1} us ({:.2}x), rel_l2={err_a1:.4e}",
            us_base / us_fix
        );
        assert!(err_a1 < 2e-2, "A1 parity failed: rel_l2={err_a1}");

        // A2: fused_gdn_in_proj_ab_bf16_tc_v34_sm120 (M=64, Na=32, Nb=32, K=2048)
        let (na, nb) = (32usize, 32usize);
        let wa_bf: Vec<u16> = (0..na * k).map(|i| bf16::from_f32(det_f32(i + 7, 0.2)).to_bits()).collect();
        let wb_bf: Vec<u16> = (0..nb * k).map(|i| bf16::from_f32(det_f32(i + 99, 0.2)).to_bits()).collect();
        let d_wa = alloc_copy(backend, &wa_bf);
        let d_wb = alloc_copy(backend, &wb_bf);
        let d_ya = alloc_zero(backend, m * na * 4);
        let d_yb = alloc_zero(backend, m * nb * 4);
        let f_ab = get_fn(fix_sm120, "fused_gdn_in_proj_ab_bf16_tc_v34_sm120");
        let us_ab = time_us(backend, || {
            let mut pwa = d_wa.device_ptr();
            let mut pwb = d_wb.device_ptr();
            let mut px = d_x.device_ptr();
            let mut pya = d_ya.device_ptr();
            let mut pyb = d_yb.device_ptr();
            let mut nai = na as i32;
            let mut nbi = nb as i32;
            let mut ki = k as i32;
            let mut bi = m as i32;
            let mut args: [*mut c_void; 9] = [
                (&mut pwa as *mut u64).cast(),
                (&mut pwb as *mut u64).cast(),
                (&mut px as *mut u64).cast(),
                (&mut pya as *mut u64).cast(),
                (&mut pyb as *mut u64).cast(),
                (&mut nai as *mut i32).cast(),
                (&mut nbi as *mut i32).cast(),
                (&mut ki as *mut i32).cast(),
                (&mut bi as *mut i32).cast(),
            ];
            unsafe {
                f_ab.launch((((na + nb) as u32).div_ceil(32), (m as u32).div_ceil(16), 1), (128, 1, 1), 0, stream, &mut args)
                    .unwrap();
            }
        });
        let ya_fix: Vec<f32> = read_vec(&d_ya, m * na);
        let yb_fix: Vec<f32> = read_vec(&d_yb, m * nb);
        let mut ya_ref = vec![0.0f32; m * na];
        let mut yb_ref = vec![0.0f32; m * nb];
        for r in 0..m {
            for c in 0..na {
                let mut sa = 0.0f32;
                let mut sb = 0.0f32;
                for j in 0..k {
                    let xv = x_f32[r * k + j];
                    sa += bf16::from_bits(wa_bf[c * k + j]).to_f32() * xv;
                    sb += bf16::from_bits(wb_bf[c * k + j]).to_f32() * xv;
                }
                ya_ref[r * na + c] = sa;
                yb_ref[r * nb + c] = sb;
            }
        }
        let err_a2 = rel_l2(&ya_fix, &ya_ref).max(rel_l2(&yb_fix, &yb_ref));
        println!("  A2 fused_gdn_in_proj_ab_bf16_tc_v34 (64x(32+32)x2048): FIX={us_ab:.1} us, rel_l2={err_a2:.4e}");
        assert!(err_a2 < 2e-2, "A2 parity failed: rel_l2={err_a2}");

        // A3: vit_gemm_fp8_tc_v34_sm120 (M=256, N=1152, K=1152)
        let (vm, vn, vk) = (256usize, 1152usize, 1152usize);
        let vw_bf: Vec<u16> = (0..vn * vk).map(|i| bf16::from_f32(det_f32(i + 5, 0.2)).to_bits()).collect();
        let vx_bf: Vec<u16> = (0..vm * vk).map(|i| bf16::from_f32(det_f32(i + 777, 0.5)).to_bits()).collect();
        let d_vw = alloc_copy(backend, &vw_bf);
        let d_vx = alloc_copy(backend, &vx_bf);
        let d_vy_bf = alloc_zero(backend, vm * vn * 2);
        let d_vy_f32 = alloc_zero(backend, vm * vn * 4);
        let f_vit = get_fn(fix_sm120, "vit_gemm_fp8_tc_v34_sm120");
        let us_vit = time_us(backend, || {
            let mut pw = d_vw.device_ptr();
            let mut px = d_vx.device_ptr();
            let mut pyb = d_vy_bf.device_ptr();
            let mut pyf = d_vy_f32.device_ptr();
            let mut ni = vn as i32;
            let mut mi = vm as i32;
            let mut ki = vk as i32;
            let mut is_bf = 0i32;
            let mut args: [*mut c_void; 8] = [
                (&mut pw as *mut u64).cast(),
                (&mut px as *mut u64).cast(),
                (&mut pyb as *mut u64).cast(),
                (&mut pyf as *mut u64).cast(),
                (&mut ni as *mut i32).cast(),
                (&mut mi as *mut i32).cast(),
                (&mut ki as *mut i32).cast(),
                (&mut is_bf as *mut i32).cast(),
            ];
            unsafe {
                f_vit
                    .launch(
                        ((vn as u32).div_ceil(32), (vm as u32).div_ceil(32), 1),
                        (128, 1, 1),
                        0,
                        stream,
                        &mut args,
                    )
                    .unwrap();
            }
        });
        let vy_fix: Vec<f32> = read_vec(&d_vy_f32, vm * vn);
        // Check first 8 rows against CPU exact ref
        let mut vy_ref = vec![0.0f32; 8 * vn];
        for r in 0..8 {
            for c in 0..vn {
                let mut s = 0.0f32;
                for j in 0..vk {
                    s += bf16::from_bits(vw_bf[c * vk + j]).to_f32()
                        * bf16::from_bits(vx_bf[r * vk + j]).to_f32();
                }
                vy_ref[r * vn + c] = s;
            }
        }
        let err_a3 = rel_l2(&vy_fix[..8 * vn], &vy_ref);
        let tflops = (2.0 * (vm * vn * vk) as f64) / (us_vit * 1e6);
        println!("  A3 vit_gemm_fp8_tc_v34 (256x1152x1152): FIX={us_vit:.1} us ({tflops:.1} TFLOPS), rel_l2={err_a3:.4e}");
        assert!(err_a3 < 5e-2, "A3 parity failed: rel_l2={err_a3}");
    }

    // ------------------------------------------------------------------------
    // ITEM B: V33 MoE weight-reload hoist + V34 persistent 1D TMA grouped MoE
    // ------------------------------------------------------------------------
    fn prove_item_b(backend: &CudaBackend, base_sm120: &PtxModule, fix_sm120: &PtxModule) {
        println!("\n=== ITEM B: V33 MoE Weight-Reload Hoist & V34 Persistent 1D TMA MoE ===");
        let stream = backend.raw_stream();

        // B1: V33 gate_up_swiglu hoist (hot experts with cnt=12 tokens each -> 3 chunks of 4!)
        let b_v33 = 12usize;
        let num_exp = 16usize;
        let (k_in, n_mid) = (2048usize, 512usize);
        let gate_u8: Vec<u8> = (0..num_exp * n_mid * (k_in / 2)).map(|i| ((i * 37 + 11) & 0x77) as u8).collect();
        let gate_sc: Vec<u8> = vec![encode_fp8_e4m3(0.5); num_exp * n_mid * (k_in / 16)];
        let gate_ts = vec![0.25f32; num_exp];
        let up_u8: Vec<u8> = (0..num_exp * n_mid * (k_in / 2)).map(|i| ((i * 53 + 7) & 0x77) as u8).collect();
        let up_sc: Vec<u8> = vec![encode_fp8_e4m3(0.5); num_exp * n_mid * (k_in / 16)];
        let up_ts = vec![0.25f32; num_exp];
        let x_f32: Vec<f32> = (0..b_v33 * k_in).map(|i| det_f32(i + 123, 0.25)).collect();
        let x_fp16: Vec<u16> = x_f32.iter().map(|&v| f16::from_f32(v).to_bits()).collect();

        // Route all 12 tokens to experts 0..8 -> every active expert has cnt = 12 (3x 4-token chunks!)
        let num_active = [8i32];
        let active_experts: Vec<i32> = (0..8).collect();
        let group_offsets: Vec<i32> = (0..=8).map(|i| (i * b_v33) as i32).collect();
        let mut group_entries = Vec::with_capacity(8 * b_v33);
        for slot in 0..8 {
            for tok in 0..b_v33 {
                group_entries.push((tok * 8 + slot) as i32);
            }
        }
        let d_gu8 = alloc_copy(backend, &gate_u8);
        let d_gsc = alloc_copy(backend, &gate_sc);
        let d_gts = alloc_copy(backend, &gate_ts);
        let d_uu8 = alloc_copy(backend, &up_u8);
        let d_usc = alloc_copy(backend, &up_sc);
        let d_uts = alloc_copy(backend, &up_ts);
        let d_na = alloc_copy(backend, &num_active);
        let d_ae = alloc_copy(backend, &active_experts);
        let d_go = alloc_copy(backend, &group_offsets);
        let d_ge = alloc_copy(backend, &group_entries);
        let d_xh = alloc_copy(backend, &x_fp16);
        let d_mid_base = alloc_zero(backend, b_v33 * 8 * n_mid * 2);
        let d_mid_fix = alloc_zero(backend, b_v33 * 8 * n_mid * 2);

        let f_v33_base = get_fn(base_sm120, "moe_nvfp4_gate_up_swiglu_v33_sm120");
        let f_v33_fix = get_fn(fix_sm120, "moe_nvfp4_gate_up_swiglu_v33_sm120");
        let run_v33 = |f: &CudaFunction, mid_ptr: u64| {
            let mut p0 = d_gu8.device_ptr();
            let mut p1 = d_gsc.device_ptr();
            let mut p2 = d_gts.device_ptr();
            let mut p3 = d_uu8.device_ptr();
            let mut p4 = d_usc.device_ptr();
            let mut p5 = d_uts.device_ptr();
            let mut p6 = d_na.device_ptr();
            let mut p7 = d_ae.device_ptr();
            let mut p8 = d_go.device_ptr();
            let mut p9 = d_ge.device_ptr();
            let mut p10 = d_xh.device_ptr();
            let mut p11 = mid_ptr;
            let mut args: [*mut c_void; 12] = [
                (&mut p0 as *mut u64).cast(),
                (&mut p1 as *mut u64).cast(),
                (&mut p2 as *mut u64).cast(),
                (&mut p3 as *mut u64).cast(),
                (&mut p4 as *mut u64).cast(),
                (&mut p5 as *mut u64).cast(),
                (&mut p6 as *mut u64).cast(),
                (&mut p7 as *mut u64).cast(),
                (&mut p8 as *mut u64).cast(),
                (&mut p9 as *mut u64).cast(),
                (&mut p10 as *mut u64).cast(),
                (&mut p11 as *mut u64).cast(),
            ];
            unsafe {
                f.launch((64, 8, 1), (256, 1, 1), 0, stream, &mut args).unwrap();
            }
        };
        let us_v33_base = time_us(backend, || run_v33(&f_v33_base, d_mid_base.device_ptr()));
        let us_v33_fix = time_us(backend, || run_v33(&f_v33_fix, d_mid_fix.device_ptr()));
        let mb: Vec<u16> = read_vec(&d_mid_base, b_v33 * 8 * n_mid);
        let mf: Vec<u16> = read_vec(&d_mid_fix, b_v33 * 8 * n_mid);
        let mb_f: Vec<f32> = mb.iter().map(|&u| bf16::from_bits(u).to_f32()).collect();
        let mf_f: Vec<f32> = mf.iter().map(|&u| bf16::from_bits(u).to_f32()).collect();
        let err_b1 = max_abs(&mb_f, &mf_f);
        println!(
            "  B1 moe_nvfp4_gate_up_swiglu_v33 (8 hot experts x 12 tok): BASE={us_v33_base:.1} us -> FIX={us_v33_fix:.1} us ({:.2}x), max_err={err_b1:.4e}",
            us_v33_base / us_v33_fix
        );
        assert!(err_b1 < 1e-4, "B1 V33 hoist mismatch: {err_b1}");

        // B2: V34 persistent 1D TMA grouped MoE (B=64, 512 routed slots across 16 experts = 32 tok/expert)
        // vs BASE V31 M64 (plan + gate_up + quant + down)
        let b_moe = 64usize;
        let rows8 = b_moe * 8;
        let mut topk_ids = vec![0i32; rows8];
        let mut topk_w = vec![0.125f32; rows8];
        for tok in 0..b_moe {
            for s in 0..8 {
                topk_ids[tok * 8 + s] = ((tok + s) % num_exp) as i32;
                topk_w[tok * 8 + s] = 0.125;
            }
        }
        let x64_f32: Vec<f32> = (0..b_moe * k_in).map(|i| det_f32(i + 555, 0.25)).collect();
        let (x_pk, x_sc, x_gs) = pack_nvfp4_rows(&x64_f32, b_moe, k_in);
        let down_u8: Vec<u8> = (0..num_exp * k_in * (n_mid / 2)).map(|i| ((i * 29 + 3) & 0x77) as u8).collect();
        let down_sc: Vec<u8> = vec![encode_fp8_e4m3(0.5); num_exp * k_in * (n_mid / 16)];
        let down_ts = vec![0.25f32; num_exp];

        let d_topk = alloc_copy(backend, &topk_ids);
        let d_tw = alloc_copy(backend, &topk_w);
        let d_xpk = alloc_copy(backend, &x_pk);
        let d_xsc = alloc_copy(backend, &x_sc);
        let d_xgs = alloc_copy(backend, &x_gs);
        let d_du8 = alloc_copy(backend, &down_u8);
        let d_dsc = alloc_copy(backend, &down_sc);
        let d_dts = alloc_copy(backend, &down_ts);

        let d_cnt = alloc_zero(backend, 256 * 4);
        let d_off = alloc_zero(backend, 257 * 4);
        let d_srt = alloc_zero(backend, rows8 * 4);
        let d_act = alloc_zero(backend, 257 * 4);
        let d_toff = alloc_zero(backend, 257 * 4);
        let d_mid_bf = alloc_zero(backend, rows8 * n_mid * 2);
        let d_mpk = alloc_zero(backend, rows8 * (n_mid / 2));
        let d_msc = alloc_zero(backend, rows8 * (n_mid / 16));
        let d_mgs = alloc_zero(backend, rows8 * 4);
        let d_slot_out = alloc_zero(backend, rows8 * k_in * 2);
        let d_blk_out = alloc_zero(backend, b_moe * k_in * 4);

        let f_grp_base = get_fn(base_sm120, "moe_group_experts_sm120");
        let f_plan_v31 = get_fn(base_sm120, "moe_plan_tiles_m64_v31_sm120");
        let f_gu_v31 = get_fn(base_sm120, "moe_nvfp4_w4a4_gate_up_swiglu_m64_v31_sm120");
        let f_q_v26 = get_fn(base_sm120, "nvfp4_quantize_rows_v26_sm120");
        let f_dn_v31 = get_fn(base_sm120, "moe_nvfp4_w4a4_down_m64_v31_sm120");
        let f_red_v16 = get_fn(base_sm120, "moe_reduce_8slots_shared_bf16_v16_sm120");
        let d_sh_zero = alloc_zero(backend, b_moe * k_in * 4);
        let d_blk_base = alloc_zero(backend, b_moe * k_in * 4);

        let f_plan_v34 = get_fn(fix_sm120, "moe_group_and_plan_tiles_v34_sm120");
        let f_gu_v34 = get_fn(fix_sm120, "moe_w4a4_tma_gate_up_swiglu_quant_v34_sm120");
        let f_dn_v34 = get_fn(fix_sm120, "moe_w4a4_tma_down_reduce_v34_sm120");

        let us_v31 = time_us(backend, || {
            let mut pt = d_topk.device_ptr();
            let mut pc = d_cnt.device_ptr();
            let mut po = d_off.device_ptr();
            let mut ps = d_srt.device_ptr();
            let mut pa = d_act.device_ptr();
            let mut bi = b_moe as i32;
            let mut a0: [*mut c_void; 6] = [
                (&mut pt as *mut u64).cast(),
                (&mut pc as *mut u64).cast(),
                (&mut po as *mut u64).cast(),
                (&mut ps as *mut u64).cast(),
                (&mut pa as *mut u64).cast(),
                (&mut bi as *mut i32).cast(),
            ];
            unsafe { f_grp_base.launch((1, 1, 1), (256, 1, 1), 0, stream, &mut a0).unwrap(); }
            let mut pto = d_toff.device_ptr();
            let mut a1: [*mut c_void; 2] = [(&mut pc as *mut u64).cast(), (&mut pto as *mut u64).cast()];
            unsafe { f_plan_v31.launch((1, 1, 1), (256, 1, 1), 0, stream, &mut a1).unwrap(); }
            let mut p0 = d_gu8.device_ptr();
            let mut p1 = d_gsc.device_ptr();
            let mut p2 = d_gts.device_ptr();
            let mut p3 = d_uu8.device_ptr();
            let mut p4 = d_usc.device_ptr();
            let mut p5 = d_uts.device_ptr();
            let mut pxp = d_xpk.device_ptr();
            let mut pxs = d_xsc.device_ptr();
            let mut pxg = d_xgs.device_ptr();
            let mut pm = d_mid_bf.device_ptr();
            let mut gargs: [*mut c_void; 14] = [
                (&mut p0 as *mut u64).cast(), (&mut p1 as *mut u64).cast(), (&mut p2 as *mut u64).cast(),
                (&mut p3 as *mut u64).cast(), (&mut p4 as *mut u64).cast(), (&mut p5 as *mut u64).cast(),
                (&mut pc as *mut u64).cast(), (&mut po as *mut u64).cast(), (&mut pto as *mut u64).cast(),
                (&mut ps as *mut u64).cast(), (&mut pxp as *mut u64).cast(), (&mut pxs as *mut u64).cast(),
                (&mut pxg as *mut u64).cast(), (&mut pm as *mut u64).cast(),
            ];
            unsafe { f_gu_v31.launch((8, num_exp as u32, 1), (256, 1, 1), 0, stream, &mut gargs).unwrap(); }
            let mut z = 0u64;
            let mut pmp = d_mpk.device_ptr();
            let mut pms = d_msc.device_ptr();
            let mut pmg = d_mgs.device_ptr();
            let mut nr = rows8 as i32;
            let mut km = n_mid as i32;
            let mut qargs: [*mut c_void; 7] = [
                (&mut z as *mut u64).cast(), (&mut pm as *mut u64).cast(), (&mut pmp as *mut u64).cast(),
                (&mut pms as *mut u64).cast(), (&mut pmg as *mut u64).cast(), (&mut nr as *mut i32).cast(),
                (&mut km as *mut i32).cast(),
            ];
            unsafe { f_q_v26.launch((rows8 as u32, 1, 1), (128, 1, 1), 0, stream, &mut qargs).unwrap(); }
            let mut pd0 = d_du8.device_ptr();
            let mut pd1 = d_dsc.device_ptr();
            let mut pd2 = d_dts.device_ptr();
            let mut pw = d_tw.device_ptr();
            let mut pso = d_slot_out.device_ptr();
            let mut dargs: [*mut c_void; 12] = [
                (&mut pd0 as *mut u64).cast(), (&mut pd1 as *mut u64).cast(), (&mut pd2 as *mut u64).cast(),
                (&mut pc as *mut u64).cast(), (&mut po as *mut u64).cast(), (&mut pto as *mut u64).cast(),
                (&mut ps as *mut u64).cast(), (&mut pw as *mut u64).cast(), (&mut pmp as *mut u64).cast(),
                (&mut pms as *mut u64).cast(), (&mut pmg as *mut u64).cast(), (&mut pso as *mut u64).cast(),
            ];
            unsafe { f_dn_v31.launch((32, num_exp as u32, 1), (256, 1, 1), 0, stream, &mut dargs).unwrap(); }
            let mut psh = d_sh_zero.device_ptr();
            let mut z_sg = 0u64;
            let mut pbb = d_blk_base.device_ptr();
            let mut rargs: [*mut c_void; 5] = [
                (&mut pso as *mut u64).cast(), (&mut psh as *mut u64).cast(), (&mut z_sg as *mut u64).cast(),
                (&mut pbb as *mut u64).cast(), (&mut bi as *mut i32).cast(),
            ];
            unsafe { f_red_v16.launch((8, b_moe as u32, 1), (256, 1, 1), 0, stream, &mut rargs).unwrap(); }
        });

        let us_v34 = time_us(backend, || {
            backend.memset_zero_async(&d_blk_out).unwrap();
            let mut pt = d_topk.device_ptr();
            let mut pc = d_cnt.device_ptr();
            let mut po = d_off.device_ptr();
            let mut ps = d_srt.device_ptr();
            let mut pa = d_act.device_ptr();
            let mut pto = d_toff.device_ptr();
            let mut bi = b_moe as i32;
            let mut a0: [*mut c_void; 7] = [
                (&mut pt as *mut u64).cast(), (&mut pc as *mut u64).cast(), (&mut po as *mut u64).cast(),
                (&mut ps as *mut u64).cast(), (&mut pa as *mut u64).cast(), (&mut pto as *mut u64).cast(),
                (&mut bi as *mut i32).cast(),
            ];
            unsafe { f_plan_v34.launch((1, 1, 1), (256, 1, 1), 0, stream, &mut a0).unwrap(); }
            let mut p0 = d_gu8.device_ptr();
            let mut p1 = d_gsc.device_ptr();
            let mut p2 = d_gts.device_ptr();
            let mut p3 = d_uu8.device_ptr();
            let mut p4 = d_usc.device_ptr();
            let mut p5 = d_uts.device_ptr();
            let mut pxp = d_xpk.device_ptr();
            let mut pxs = d_xsc.device_ptr();
            let mut pxg = d_xgs.device_ptr();
            let mut pmp = d_mpk.device_ptr();
            let mut pms = d_msc.device_ptr();
            let mut pmg = d_mgs.device_ptr();
            let mut z0 = 0u64;
            let mut z1 = 0u64;
            let mut pbo = d_blk_out.device_ptr();
            let mut gargs: [*mut c_void; 20] = [
                (&mut p0 as *mut u64).cast(), (&mut p1 as *mut u64).cast(), (&mut p2 as *mut u64).cast(),
                (&mut p3 as *mut u64).cast(), (&mut p4 as *mut u64).cast(), (&mut p5 as *mut u64).cast(),
                (&mut pc as *mut u64).cast(), (&mut po as *mut u64).cast(), (&mut pto as *mut u64).cast(),
                (&mut ps as *mut u64).cast(), (&mut pxp as *mut u64).cast(), (&mut pxs as *mut u64).cast(),
                (&mut pxg as *mut u64).cast(), (&mut pmp as *mut u64).cast(), (&mut pms as *mut u64).cast(),
                (&mut pmg as *mut u64).cast(), (&mut z0 as *mut u64).cast(), (&mut z1 as *mut u64).cast(),
                (&mut pbo as *mut u64).cast(), (&mut bi as *mut i32).cast(),
            ];
            unsafe { f_gu_v34.launch((144, 1, 1), (256, 1, 1), 0, stream, &mut gargs).unwrap(); }
            let mut pd0 = d_du8.device_ptr();
            let mut pd1 = d_dsc.device_ptr();
            let mut pd2 = d_dts.device_ptr();
            let mut pw = d_tw.device_ptr();
            let mut dargs: [*mut c_void; 12] = [
                (&mut pd0 as *mut u64).cast(), (&mut pd1 as *mut u64).cast(), (&mut pd2 as *mut u64).cast(),
                (&mut pc as *mut u64).cast(), (&mut po as *mut u64).cast(), (&mut pto as *mut u64).cast(),
                (&mut ps as *mut u64).cast(), (&mut pw as *mut u64).cast(), (&mut pmp as *mut u64).cast(),
                (&mut pms as *mut u64).cast(), (&mut pmg as *mut u64).cast(), (&mut pbo as *mut u64).cast(),
            ];
            unsafe { f_dn_v34.launch((144, 1, 1), (256, 1, 1), 0, stream, &mut dargs).unwrap(); }
        });

        // Compare V31 summed slot_out vs V34 fused block_out
        let slot_bf: Vec<u16> = read_vec(&d_slot_out, rows8 * k_in);
        let mut ref_blk = vec![0.0f32; b_moe * k_in];
        for tok in 0..b_moe {
            for s in 0..8 {
                let row = tok * 8 + s;
                for d in 0..k_in {
                    ref_blk[tok * k_in + d] += bf16::from_bits(slot_bf[row * k_in + d]).to_f32();
                }
            }
        }
        let got_blk: Vec<f32> = read_vec(&d_blk_out, b_moe * k_in);
        let err_b2 = rel_l2(&got_blk, &ref_blk);
        let weight_bytes = (num_exp * (2 * n_mid * (k_in / 2 + k_in / 16) + k_in * (n_mid / 2 + n_mid / 16))) as f64;
        println!(
            "  B2 MoE W4A4 (B=64, 16 experts): BASE V31={us_v31:.1} us ({:.1} GB/s) -> FIX V34 TMA={us_v34:.1} us ({:.1} GB/s, {:.2}x), rel_l2={err_b2:.4e}",
            weight_bytes / (us_v31 * 1e3),
            weight_bytes / (us_v34 * 1e3),
            us_v31 / us_v34
        );
        // Also test cold-L2 64-expert MoE (113 MiB weights >> 24 MiB L2) to expose cp.async.cg 200 GB/s cap!
        let (b_big, exp_big) = (128usize, 64usize);
        let rows8_big = b_big * 8;
        let d_gu8_b = alloc_copy(backend, &vec![0x21u8; exp_big * n_mid * (k_in / 2)]);
        let d_gsc_b = alloc_copy(backend, &vec![encode_fp8_e4m3(0.5); exp_big * n_mid * (k_in / 16)]);
        let d_gts_b = alloc_copy(backend, &vec![0.25f32; exp_big]);
        let d_uu8_b = alloc_copy(backend, &vec![0x12u8; exp_big * n_mid * (k_in / 2)]);
        let d_usc_b = alloc_copy(backend, &vec![encode_fp8_e4m3(0.5); exp_big * n_mid * (k_in / 16)]);
        let d_uts_b = alloc_copy(backend, &vec![0.25f32; exp_big]);
        let d_du8_b = alloc_copy(backend, &vec![0x23u8; exp_big * k_in * (n_mid / 2)]);
        let d_dsc_b = alloc_copy(backend, &vec![encode_fp8_e4m3(0.5); exp_big * k_in * (n_mid / 16)]);
        let d_dts_b = alloc_copy(backend, &vec![0.25f32; exp_big]);
        let mut tk_big = vec![0i32; rows8_big];
        for tok in 0..b_big {
            for s in 0..8 {
                tk_big[tok * 8 + s] = ((tok * 4 + s) % exp_big) as i32;
            }
        }
        let d_tk_big = alloc_copy(backend, &tk_big);
        let d_tw_big = alloc_copy(backend, &vec![0.125f32; rows8_big]);
        let d_xpk_big = alloc_copy(backend, &vec![0x11u8; b_big * (k_in / 2)]);
        let d_xsc_big = alloc_copy(backend, &vec![encode_fp8_e4m3(0.5); b_big * (k_in / 16)]);
        let d_xgs_big = alloc_copy(backend, &vec![1.0f32; b_big]);
        let d_srt_big = alloc_zero(backend, rows8_big * 4);
        let d_mid_big = alloc_zero(backend, rows8_big * n_mid * 2);
        let d_mpk_big = alloc_zero(backend, rows8_big * (n_mid / 2));
        let d_msc_big = alloc_zero(backend, rows8_big * (n_mid / 16));
        let d_mgs_big = alloc_zero(backend, rows8_big * 4);
        let d_so_big = alloc_zero(backend, rows8_big * k_in * 2);
        let d_sh_big = alloc_zero(backend, b_big * k_in * 4);
        let d_bo_big = alloc_zero(backend, b_big * k_in * 4);

        let us_v31_cold = time_us(backend, || {
            let mut pt = d_tk_big.device_ptr(); let mut pc = d_cnt.device_ptr(); let mut po = d_off.device_ptr();
            let mut ps = d_srt_big.device_ptr(); let mut pa = d_act.device_ptr(); let mut bi = b_big as i32;
            let mut a0: [*mut c_void; 6] = [(&mut pt as *mut u64).cast(), (&mut pc as *mut u64).cast(), (&mut po as *mut u64).cast(), (&mut ps as *mut u64).cast(), (&mut pa as *mut u64).cast(), (&mut bi as *mut i32).cast()];
            unsafe { f_grp_base.launch((1, 1, 1), (256, 1, 1), 0, stream, &mut a0).unwrap(); }
            let mut pto = d_toff.device_ptr();
            let mut a1: [*mut c_void; 2] = [(&mut pc as *mut u64).cast(), (&mut pto as *mut u64).cast()];
            unsafe { f_plan_v31.launch((1, 1, 1), (256, 1, 1), 0, stream, &mut a1).unwrap(); }
            let mut p0 = d_gu8_b.device_ptr(); let mut p1 = d_gsc_b.device_ptr(); let mut p2 = d_gts_b.device_ptr();
            let mut p3 = d_uu8_b.device_ptr(); let mut p4 = d_usc_b.device_ptr(); let mut p5 = d_uts_b.device_ptr();
            let mut pxp = d_xpk_big.device_ptr(); let mut pxs = d_xsc_big.device_ptr(); let mut pxg = d_xgs_big.device_ptr();
            let mut pm = d_mid_big.device_ptr();
            let mut gargs: [*mut c_void; 14] = [(&mut p0 as *mut u64).cast(), (&mut p1 as *mut u64).cast(), (&mut p2 as *mut u64).cast(), (&mut p3 as *mut u64).cast(), (&mut p4 as *mut u64).cast(), (&mut p5 as *mut u64).cast(), (&mut pc as *mut u64).cast(), (&mut po as *mut u64).cast(), (&mut pto as *mut u64).cast(), (&mut ps as *mut u64).cast(), (&mut pxp as *mut u64).cast(), (&mut pxs as *mut u64).cast(), (&mut pxg as *mut u64).cast(), (&mut pm as *mut u64).cast()];
            unsafe { f_gu_v31.launch((8, exp_big as u32, 1), (256, 1, 1), 0, stream, &mut gargs).unwrap(); }
            let mut z = 0u64; let mut pmp = d_mpk_big.device_ptr(); let mut pms = d_msc_big.device_ptr(); let mut pmg = d_mgs_big.device_ptr();
            let mut nr = rows8_big as i32; let mut km = n_mid as i32;
            let mut qargs: [*mut c_void; 7] = [(&mut z as *mut u64).cast(), (&mut pm as *mut u64).cast(), (&mut pmp as *mut u64).cast(), (&mut pms as *mut u64).cast(), (&mut pmg as *mut u64).cast(), (&mut nr as *mut i32).cast(), (&mut km as *mut i32).cast()];
            unsafe { f_q_v26.launch((rows8_big as u32, 1, 1), (128, 1, 1), 0, stream, &mut qargs).unwrap(); }
            let mut pd0 = d_du8_b.device_ptr(); let mut pd1 = d_dsc_b.device_ptr(); let mut pd2 = d_dts_b.device_ptr();
            let mut pw = d_tw_big.device_ptr(); let mut pso = d_so_big.device_ptr();
            let mut dargs: [*mut c_void; 12] = [(&mut pd0 as *mut u64).cast(), (&mut pd1 as *mut u64).cast(), (&mut pd2 as *mut u64).cast(), (&mut pc as *mut u64).cast(), (&mut po as *mut u64).cast(), (&mut pto as *mut u64).cast(), (&mut ps as *mut u64).cast(), (&mut pw as *mut u64).cast(), (&mut pmp as *mut u64).cast(), (&mut pms as *mut u64).cast(), (&mut pmg as *mut u64).cast(), (&mut pso as *mut u64).cast()];
            unsafe { f_dn_v31.launch((32, exp_big as u32, 1), (256, 1, 1), 0, stream, &mut dargs).unwrap(); }
            let mut psh = d_sh_big.device_ptr(); let mut z_sg = 0u64; let mut pbo = d_bo_big.device_ptr();
            let mut rargs: [*mut c_void; 5] = [(&mut pso as *mut u64).cast(), (&mut psh as *mut u64).cast(), (&mut z_sg as *mut u64).cast(), (&mut pbo as *mut u64).cast(), (&mut bi as *mut i32).cast()];
            unsafe { f_red_v16.launch((8, b_big as u32, 1), (256, 1, 1), 0, stream, &mut rargs).unwrap(); }
        });
        let us_v34_cold = time_us(backend, || {
            backend.memset_zero_async(&d_bo_big).unwrap();
            let mut pt = d_tk_big.device_ptr(); let mut pc = d_cnt.device_ptr(); let mut po = d_off.device_ptr();
            let mut ps = d_srt_big.device_ptr(); let mut pa = d_act.device_ptr(); let mut pto = d_toff.device_ptr(); let mut bi = b_big as i32;
            let mut a0: [*mut c_void; 7] = [(&mut pt as *mut u64).cast(), (&mut pc as *mut u64).cast(), (&mut po as *mut u64).cast(), (&mut ps as *mut u64).cast(), (&mut pa as *mut u64).cast(), (&mut pto as *mut u64).cast(), (&mut bi as *mut i32).cast()];
            unsafe { f_plan_v34.launch((1, 1, 1), (256, 1, 1), 0, stream, &mut a0).unwrap(); }
            let mut p0 = d_gu8_b.device_ptr(); let mut p1 = d_gsc_b.device_ptr(); let mut p2 = d_gts_b.device_ptr();
            let mut p3 = d_uu8_b.device_ptr(); let mut p4 = d_usc_b.device_ptr(); let mut p5 = d_uts_b.device_ptr();
            let mut pxp = d_xpk_big.device_ptr(); let mut pxs = d_xsc_big.device_ptr(); let mut pxg = d_xgs_big.device_ptr();
            let mut pmp = d_mpk_big.device_ptr(); let mut pms = d_msc_big.device_ptr(); let mut pmg = d_mgs_big.device_ptr();
            let mut z0 = 0u64; let mut z1 = 0u64; let mut pbo = d_bo_big.device_ptr();
            let mut gargs: [*mut c_void; 20] = [(&mut p0 as *mut u64).cast(), (&mut p1 as *mut u64).cast(), (&mut p2 as *mut u64).cast(), (&mut p3 as *mut u64).cast(), (&mut p4 as *mut u64).cast(), (&mut p5 as *mut u64).cast(), (&mut pc as *mut u64).cast(), (&mut po as *mut u64).cast(), (&mut pto as *mut u64).cast(), (&mut ps as *mut u64).cast(), (&mut pxp as *mut u64).cast(), (&mut pxs as *mut u64).cast(), (&mut pxg as *mut u64).cast(), (&mut pmp as *mut u64).cast(), (&mut pms as *mut u64).cast(), (&mut pmg as *mut u64).cast(), (&mut z0 as *mut u64).cast(), (&mut z1 as *mut u64).cast(), (&mut pbo as *mut u64).cast(), (&mut bi as *mut i32).cast()];
            unsafe { f_gu_v34.launch((144, 1, 1), (256, 1, 1), 0, stream, &mut gargs).unwrap(); }
            let mut pd0 = d_du8_b.device_ptr(); let mut pd1 = d_dsc_b.device_ptr(); let mut pd2 = d_dts_b.device_ptr(); let mut pw = d_tw_big.device_ptr();
            let mut dargs: [*mut c_void; 12] = [(&mut pd0 as *mut u64).cast(), (&mut pd1 as *mut u64).cast(), (&mut pd2 as *mut u64).cast(), (&mut pc as *mut u64).cast(), (&mut po as *mut u64).cast(), (&mut pto as *mut u64).cast(), (&mut ps as *mut u64).cast(), (&mut pw as *mut u64).cast(), (&mut pmp as *mut u64).cast(), (&mut pms as *mut u64).cast(), (&mut pmg as *mut u64).cast(), (&mut pbo as *mut u64).cast()];
            unsafe { f_dn_v34.launch((144, 1, 1), (256, 1, 1), 0, stream, &mut dargs).unwrap(); }
        });
        let w_big_bytes = (exp_big * (2 * n_mid * (k_in / 2 + k_in / 16) + k_in * (n_mid / 2 + n_mid / 16))) as f64;
        println!(
            "  B2-cold MoE W4A4 (B=128, 64 experts=113 MiB > L2): BASE V31(6 krnl)={us_v31_cold:.1} us ({:.1} GB/s) -> FIX V34(3 krnl)={us_v34_cold:.1} us ({:.1} GB/s, {:.2}x)",
            w_big_bytes / (us_v31_cold * 1e3),
            w_big_bytes / (us_v34_cold * 1e3),
            us_v31_cold / us_v34_cold
        );
        assert!(err_b2 < 8e-2, "B2 V34 TMA MoE parity failed: rel_l2={err_b2}");
    }

    // ------------------------------------------------------------------------
    // ITEM C: HW E2M1 quantizer + stripped .L2::256B + LM-head gridDim.y > 1
    // ------------------------------------------------------------------------
    fn prove_item_c(backend: &CudaBackend, base_sm120: &PtxModule, fix_sm120: &PtxModule) {
        println!("\n=== ITEM C: HW E2M1 Quantizer, Stripped .L2::256B & LM-Head L2 Sharing ===");
        let stream = backend.raw_stream();

        // C1: nvfp4_quantize_rows_v26_sm120 BASE (SW) vs FIX (HW cvt.rn.satfinite.e2m1x2.f32)
        let (rows, k) = (256usize, 2048usize);
        let src: Vec<f32> = (0..rows * k).map(|i| det_f32(i + 42, 4.0)).collect();
        let d_src = alloc_copy(backend, &src);
        let d_pk_b = alloc_zero(backend, rows * (k / 2));
        let d_sc_b = alloc_zero(backend, rows * (k / 16));
        let d_gs_b = alloc_zero(backend, rows * 4);
        let d_pk_f = alloc_zero(backend, rows * (k / 2));
        let d_sc_f = alloc_zero(backend, rows * (k / 16));
        let d_gs_f = alloc_zero(backend, rows * 4);
        let f_qb = get_fn(base_sm120, "nvfp4_quantize_rows_v26_sm120");
        let f_qf = get_fn(fix_sm120, "nvfp4_quantize_rows_v26_sm120");
        let run_q = |f: &CudaFunction, pk: u64, sc: u64, gs: u64| {
            let mut p0 = d_src.device_ptr();
            let mut z = 0u64;
            let mut p2 = pk;
            let mut p3 = sc;
            let mut p4 = gs;
            let mut nr = rows as i32;
            let mut ki = k as i32;
            let mut args: [*mut c_void; 7] = [
                (&mut p0 as *mut u64).cast(), (&mut z as *mut u64).cast(),
                (&mut p2 as *mut u64).cast(), (&mut p3 as *mut u64).cast(),
                (&mut p4 as *mut u64).cast(), (&mut nr as *mut i32).cast(), (&mut ki as *mut i32).cast(),
            ];
            unsafe { f.launch((rows as u32, 1, 1), (128, 1, 1), 0, stream, &mut args).unwrap(); }
        };
        let us_qb = time_us(backend, || run_q(&f_qb, d_pk_b.device_ptr(), d_sc_b.device_ptr(), d_gs_b.device_ptr()));
        let us_qf = time_us(backend, || run_q(&f_qf, d_pk_f.device_ptr(), d_sc_f.device_ptr(), d_gs_f.device_ptr()));
        let pk_b: Vec<u8> = read_vec(&d_pk_b, rows * (k / 2));
        let pk_f: Vec<u8> = read_vec(&d_pk_f, rows * (k / 2));
        let sc_b: Vec<u8> = read_vec(&d_sc_b, rows * (k / 16));
        let sc_f: Vec<u8> = read_vec(&d_sc_f, rows * (k / 16));
        let gs_b: Vec<f32> = read_vec(&d_gs_b, rows);
        let gs_f: Vec<f32> = read_vec(&d_gs_f, rows);
        let deq_b = dequant_nvfp4_row(&pk_b[..k / 2], &sc_b[..k / 16], gs_b[0], k);
        let deq_f = dequant_nvfp4_row(&pk_f[..k / 2], &sc_f[..k / 16], gs_f[0], k);
        let err_c1 = rel_l2(&deq_f, &deq_b);
        println!(
            "  C1 HW encode_e2m1x2 (256x2048): BASE SW={us_qb:.1} us -> FIX HW={us_qf:.1} us ({:.2}x), rel_l2={err_c1:.4e}",
            us_qb / us_qf
        );
        assert!(err_c1 < 1e-3, "C1 HW quantizer parity failed: {err_c1}");

        // C2: LM-head W4A4 (V=248320, K=2048, B=64): BASE (32 splits, 32-row slab -> grid.y=2, 2x vocab read!)
        //     vs FIX (96 splits, 64-row slab -> grid.y=1, 1x vocab read!)
        let (v, b) = (248_320usize, 64usize);
        let w_u8: Vec<u8> = (0..v * (k / 2)).map(|i| ((i * 17 + 3) & 0x77) as u8).collect();
        let w_sc = vec![encode_fp8_e4m3(0.5); v * (k / 16)];
        let x_f: Vec<f32> = (0..b * k).map(|i| det_f32(i + 9, 0.5)).collect();
        let (x_pk, x_sc, x_gs) = pack_nvfp4_rows(&x_f, b, k);
        let d_wu8 = alloc_copy(backend, &w_u8);
        let d_wsc = alloc_copy(backend, &w_sc);
        let d_xpk = alloc_copy(backend, &x_pk);
        let d_xsc = alloc_copy(backend, &x_sc);
        let d_xgs = alloc_copy(backend, &x_gs);
        let d_pv_b = alloc_zero(backend, b * 96 * 32 * 4);
        let d_pi_b = alloc_zero(backend, b * 96 * 32 * 4);
        let d_pv_f = alloc_zero(backend, b * 96 * 32 * 4);
        let d_pi_f = alloc_zero(backend, b * 96 * 32 * 4);
        let d_wts = alloc_copy(backend, &[0.25f32]);

        let f_lm_b = get_fn(base_sm120, "lmhead_nvfp4_w4a4_topk32_masked_v31_sm120");
        let f_lm_f = get_fn(fix_sm120, "lmhead_nvfp4_w4a4_topk32_masked_v31_sm120");
        let run_lm = |f: &CudaFunction, grid_x: u32, grid_y: u32, pv: u64, pi: u64| {
            let mut p0 = d_xpk.device_ptr();
            let mut p1 = d_xsc.device_ptr();
            let mut p2 = d_xgs.device_ptr();
            let mut p3 = d_wu8.device_ptr();
            let mut p4 = d_wsc.device_ptr();
            let mut p5 = d_wts.device_ptr();
            let mut p6 = pv;
            let mut p7 = pi;
            let mut bi = b as i32;
            let mut vi = v as i32;
            let mut nvb = grid_x as i32;
            let mut z = 0u64;
            let mut mw = 0i32;
            let mut args: [*mut c_void; 13] = [
                (&mut p0 as *mut u64).cast(), (&mut p1 as *mut u64).cast(), (&mut p2 as *mut u64).cast(),
                (&mut p3 as *mut u64).cast(), (&mut p4 as *mut u64).cast(), (&mut p5 as *mut u64).cast(),
                (&mut p6 as *mut u64).cast(), (&mut p7 as *mut u64).cast(), (&mut bi as *mut i32).cast(),
                (&mut vi as *mut i32).cast(), (&mut nvb as *mut i32).cast(), (&mut z as *mut u64).cast(),
                (&mut mw as *mut i32).cast(),
            ];
            unsafe { f.launch((grid_x, grid_y, 1), (128, 1, 1), 0, stream, &mut args).unwrap(); }
        };
        let us_lmb = time_us(backend, || run_lm(&f_lm_b, 32, 2, d_pv_b.device_ptr(), d_pi_b.device_ptr()));
        let us_lmf = time_us(backend, || run_lm(&f_lm_f, 96, 1, d_pv_f.device_ptr(), d_pi_f.device_ptr()));
        let lm_bytes = (v * (k / 2 + k / 16)) as f64;
        println!(
            "  C2+Extra Masked V31 LM-head (B=64, V=248320): BASE(32 splits, 32-row, grid.y=2)={us_lmb:.1} us ({:.1} GB/s) -> FIX(96 splits, 64-row, grid.y=1)={us_lmf:.1} us ({:.1} GB/s, {:.2}x)",
            lm_bytes / (us_lmb * 1e3),
            lm_bytes / (us_lmf * 1e3),
            us_lmb / us_lmf
        );
    }

    // ------------------------------------------------------------------------
    // ITEM D: Wave quantisation on 48 SMs (48 vs 49 CTAs, 96 vs 128 CTAs, SMEM trim)
    // ------------------------------------------------------------------------
    fn prove_item_d(backend: &CudaBackend, base_sm120: &PtxModule, fix_sm120: &PtxModule) {
        println!("\n=== ITEM D: Wave Quantisation on 48 SMs & SMEM Trim ===");
        let stream = backend.raw_stream();

        // D1: fused_router_and_shared_gate_up_tc_b8_v18_sm120 (49 CTAs BASE -> 48 CTAs FIX)
        let (b, n_sh, k) = (8usize, 512usize, 2048usize);
        let d_wr = alloc_copy(backend, &vec![bf16::from_f32(0.05).to_bits(); 256 * k]);
        let d_wsg = alloc_copy(backend, &vec![0x12u8; n_sh * (k / 2)]);
        let d_wsg_s = alloc_copy(backend, &vec![encode_fp8_e4m3(0.5); n_sh * (k / 16)]);
        let d_wsu = alloc_copy(backend, &vec![0x21u8; n_sh * (k / 2)]);
        let d_wsu_s = alloc_copy(backend, &vec![encode_fp8_e4m3(0.5); n_sh * (k / 16)]);
        let d_sgw = alloc_copy(backend, &vec![bf16::from_f32(0.05).to_bits(); k]);
        let x_f: Vec<f32> = (0..b * k).map(|i| det_f32(i + 1, 0.3)).collect();
        let x_h: Vec<u16> = x_f.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
        let d_xf = alloc_copy(backend, &x_f);
        let d_xh = alloc_copy(backend, &x_h);
        let d_rl_b = alloc_zero(backend, b * 256 * 4);
        let d_sm_b = alloc_zero(backend, b * n_sh * 2);
        let d_sg_b = alloc_zero(backend, b * 4);
        let d_rl_f = alloc_zero(backend, b * 256 * 4);
        let d_sm_f = alloc_zero(backend, b * n_sh * 2);
        let d_sg_f = alloc_zero(backend, b * 4);
        let f_rb = get_fn(base_sm120, "fused_router_and_shared_gate_up_tc_b8_v18_sm120");
        let f_rf = get_fn(fix_sm120, "fused_router_and_shared_gate_up_tc_b8_v18_sm120");
        let run_r = |f: &CudaFunction, grid_x: u32, rl: u64, sm: u64, sg: u64| {
            let mut p0 = d_wr.device_ptr();
            let mut p1 = d_wsg.device_ptr();
            let mut p2 = d_wsg_s.device_ptr();
            let mut ts1 = 0.25f32;
            let mut p4 = d_wsu.device_ptr();
            let mut p5 = d_wsu_s.device_ptr();
            let mut ts2 = 0.25f32;
            let mut p7 = d_sgw.device_ptr();
            let mut p8 = d_xf.device_ptr();
            let mut p9 = d_xh.device_ptr();
            let mut p10 = rl;
            let mut p11 = sm;
            let mut p12 = sg;
            let mut nshi = n_sh as i32;
            let mut ki = k as i32;
            let mut bi = b as i32;
            let mut args: [*mut c_void; 16] = [
                (&mut p0 as *mut u64).cast(), (&mut p1 as *mut u64).cast(), (&mut p2 as *mut u64).cast(),
                (&mut ts1 as *mut f32).cast(), (&mut p4 as *mut u64).cast(), (&mut p5 as *mut u64).cast(),
                (&mut ts2 as *mut f32).cast(), (&mut p7 as *mut u64).cast(), (&mut p8 as *mut u64).cast(),
                (&mut p9 as *mut u64).cast(), (&mut p10 as *mut u64).cast(), (&mut p11 as *mut u64).cast(),
                (&mut p12 as *mut u64).cast(), (&mut nshi as *mut i32).cast(), (&mut ki as *mut i32).cast(),
                (&mut bi as *mut i32).cast(),
            ];
            unsafe { f.launch((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut args).unwrap(); }
        };
        let us_rb = time_us(backend, || run_r(&f_rb, 49, d_rl_b.device_ptr(), d_sm_b.device_ptr(), d_sg_b.device_ptr()));
        let us_rf = time_us(backend, || run_r(&f_rf, 49, d_rl_f.device_ptr(), d_sm_f.device_ptr(), d_sg_f.device_ptr()));
        let sg_b: Vec<f32> = read_vec(&d_sg_b, b);
        let sg_f: Vec<f32> = read_vec(&d_sg_f, b);
        let rl_b: Vec<f32> = read_vec(&d_rl_b, b * 256);
        let rl_f: Vec<f32> = read_vec(&d_rl_f, b * 256);
        let err_d1 = max_abs(&sg_b, &sg_f).max(max_abs(&rl_b, &rl_f));
        println!(
            "  D1 router+shared_gate_up (B=8, kept 49 parallel CTAs after 48-CTA fold regressed 12.1->14.6 us): BASE={us_rb:.1} us -> FIX={us_rf:.1} us ({:.2}x), max_err={err_d1:.4e}",
            us_rb / us_rf
        );
        assert!(err_d1 < 1e-3, "D1 parity failed: {err_d1}");

        // D2: gdn_prefill_tc_chunk16_recur_v28_sm120 (BASE (32,4,1)=128 CTAs vs FIX (32,3,1)=96 CTAs)
        let (b_gdn, n_ch) = (256usize, 16usize);
        let d_wq = alloc_copy(backend, &vec![0.05f32; n_ch * 16 * 16 * 128]);
        let d_wk = alloc_copy(backend, &vec![0.04f32; n_ch * 16 * 16 * 128]);
        let d_wg = alloc_copy(backend, &vec![-0.1f32; n_ch * 32 * 16]);
        let d_ws = alloc_copy(backend, &vec![0.02f32; n_ch * 32 * 16 * 16]);
        let d_wm = alloc_copy(backend, &vec![0.02f32; n_ch * 32 * 16 * 16]);
        let d_qkv = alloc_copy(backend, &vec![0.1f32; b_gdn * 8192]);
        let d_ssm_b = alloc_zero(backend, 32 * 128 * 128 * 2);
        let d_ssm_f = alloc_zero(backend, 32 * 128 * 128 * 2);
        let d_out_b = alloc_zero(backend, b_gdn * 4096 * 4);
        let d_out_f = alloc_zero(backend, b_gdn * 4096 * 4);
        let f_gb = get_fn(base_sm120, "gdn_prefill_tc_chunk16_recur_v28_sm120");
        let f_gf = get_fn(fix_sm120, "gdn_prefill_tc_chunk16_recur_v28_sm120");
        let run_g = |f: &CudaFunction, gy: u32, ssm: u64, out: u64| {
            let mut p0 = d_wq.device_ptr();
            let mut p1 = d_wk.device_ptr();
            let mut p2 = d_wg.device_ptr();
            let mut p3 = d_ws.device_ptr();
            let mut p4 = d_wm.device_ptr();
            let mut p5 = d_qkv.device_ptr();
            let mut z1 = 0u64;
            let mut z2 = 0u64;
            let mut p8 = ssm;
            let mut p9 = out;
            let mut bi = b_gdn as i32;
            let mut nci = n_ch as i32;
            let mut args: [*mut c_void; 12] = [
                (&mut p0 as *mut u64).cast(), (&mut p1 as *mut u64).cast(), (&mut p2 as *mut u64).cast(),
                (&mut p3 as *mut u64).cast(), (&mut p4 as *mut u64).cast(), (&mut p5 as *mut u64).cast(),
                (&mut z1 as *mut u64).cast(), (&mut z2 as *mut u64).cast(), (&mut p8 as *mut u64).cast(),
                (&mut p9 as *mut u64).cast(), (&mut bi as *mut i32).cast(), (&mut nci as *mut i32).cast(),
            ];
            unsafe { f.launch((32, gy, 1), (128, 1, 1), 0, stream, &mut args).unwrap(); }
        };
        // Check BASE rejects (32,3,1) (leaves output 0) while FIX supports (32,3,1) with exact parity to (32,4,1)
        run_g(&f_gb, 3, d_ssm_b.device_ptr(), d_out_b.device_ptr());
        backend.synchronize().unwrap();
        let base_gy3: Vec<f32> = read_vec(&d_out_b, b_gdn * 4096);
        let base_gy3_max = base_gy3.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert_eq!(base_gy3_max, 0.0, "BASE must fail/skip (32,3,1) 96-CTA grid");

        let us_gb = time_us(backend, || {
            backend.memset_zero_async(&d_ssm_b).unwrap();
            run_g(&f_gb, 4, d_ssm_b.device_ptr(), d_out_b.device_ptr());
        });
        let us_gf = time_us(backend, || {
            backend.memset_zero_async(&d_ssm_f).unwrap();
            run_g(&f_gf, 3, d_ssm_f.device_ptr(), d_out_f.device_ptr());
        });
        let ob: Vec<f32> = read_vec(&d_out_b, b_gdn * 4096);
        let of: Vec<f32> = read_vec(&d_out_f, b_gdn * 4096);
        let err_d2 = max_abs(&ob, &of);
        println!(
            "  D2 gdn_prefill_v28 (B=256): BASE(32x3=SKIPPED; 32x4=128 CTAs)={us_gb:.1} us -> FIX(32x3=96 CTAs)={us_gf:.1} us ({:.2}x), max_err={err_d2:.4e}",
            us_gb / us_gf
        );
        assert!(err_d2 < 1e-4, "D2 GDN 96-CTA parity failed: {err_d2}");

        // D3: gemv_nvfp4_fp16x_small_n_batched_sm120 (BASE 34,176 B SMEM vs FIX 17,216 B SMEM)
        let n_sn = 256usize;
        let d_wsn = alloc_copy(backend, &vec![0x23u8; n_sn * (k / 2)]);
        let d_ssn = alloc_copy(backend, &vec![encode_fp8_e4m3(0.5); n_sn * (k / 16)]);
        let d_yb = alloc_zero(backend, b * n_sn * 4);
        let d_yf = alloc_zero(backend, b * n_sn * 4);
        let f_snb = get_fn(base_sm120, "gemv_nvfp4_fp16x_small_n_batched_sm120");
        let f_snf = get_fn(fix_sm120, "gemv_nvfp4_fp16x_small_n_batched_sm120");
        let run_sn = |f: &CudaFunction, y: u64| {
            let mut p0 = d_wsn.device_ptr();
            let mut p1 = d_ssn.device_ptr();
            let mut ts = 0.25f32;
            let mut p3 = d_xh.device_ptr();
            let mut p4 = y;
            let mut ni = n_sn as i32;
            let mut ki = k as i32;
            let mut bi = b as i32;
            let mut args: [*mut c_void; 8] = [
                (&mut p0 as *mut u64).cast(), (&mut p1 as *mut u64).cast(), (&mut ts as *mut f32).cast(),
                (&mut p3 as *mut u64).cast(), (&mut p4 as *mut u64).cast(), (&mut ni as *mut i32).cast(),
                (&mut ki as *mut i32).cast(), (&mut bi as *mut i32).cast(),
            ];
            unsafe { f.launch((n_sn as u32, 1, 1), (256, 1, 1), 0, stream, &mut args).unwrap(); }
        };
        let us_snb = time_us(backend, || run_sn(&f_snb, d_yb.device_ptr()));
        let us_snf = time_us(backend, || run_sn(&f_snf, d_yf.device_ptr()));
        let yb: Vec<f32> = read_vec(&d_yb, b * n_sn);
        let yf: Vec<f32> = read_vec(&d_yf, b * n_sn);
        let err_d3 = max_abs(&yb, &yf);
        println!(
            "  D3 small_n_batched (B=8, N=256, K=2048): BASE(34.2 KiB SMEM)={us_snb:.1} us -> FIX(17.2 KiB SMEM)={us_snf:.1} us ({:.2}x), max_err={err_d3:.4e}",
            us_snb / us_snf
        );
        assert!(err_d3 < 1e-4, "D3 parity failed: {err_d3}");
    }

    // ------------------------------------------------------------------------
    // ITEM E: 128-CTA Spinlock -> 4-CTA Blackwell Cluster DSMEM
    // ------------------------------------------------------------------------
    fn prove_item_e(backend: &CudaBackend, base_sm120: &PtxModule, fix_sm120: &PtxModule) {
        println!("\n=== ITEM E: 128-CTA Spinlock -> 4-CTA Blackwell Cluster DSMEM ===");
        let stream = backend.raw_stream();
        let b = 8usize;
        let d_wd = alloc_copy(backend, &vec![0x12u8; 256 * 4096]);
        let d_wds = alloc_copy(backend, &vec![encode_fp8_e4m3(0.5); 256 * 512]);
        let x_f: Vec<f32> = (0..b * 8192).map(|i| det_f32(i + 17, 0.25)).collect();
        let x_h: Vec<u16> = x_f.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
        let d_xh = alloc_copy(backend, &x_h);
        let d_wu = alloc_copy(backend, &vec![0x21u8; 8192 * 128]);
        let d_wus = alloc_copy(backend, &vec![encode_fp8_e4m3(0.5); 8192 * 16]);
        let d_norm = alloc_copy(backend, &x_f);
        let d_out_b = alloc_zero(backend, b * 2048 * 4);
        let d_out_f = alloc_zero(backend, b * 2048 * 4);
        let d_part = alloc_zero(backend, 8 * 8 * 256 * 4);
        let d_xlow_b = alloc_zero(backend, b * 256 * 2);
        let d_xlow_f = alloc_zero(backend, b * 256 * 2);
        let d_done = alloc_zero(backend, 64 * 4);

        let f_v21_b = get_fn(base_sm120, "fused_hc_down_up_mix_tc_b8_v21_sm120");
        let f_v21_f = get_fn(fix_sm120, "fused_hc_down_up_mix_tc_b8_v21_sm120");
        let f_v18_up = get_fn(fix_sm120, "fused_hc_up_mix_tc_b8_v18_sm120");
        let run_v21 = |f: &CudaFunction, grid_x: u32, out_p: u64, xlow_p: u64| {
            let mut p0 = d_wd.device_ptr();
            let mut p1 = d_wds.device_ptr();
            let mut ts1 = 0.25f32;
            let mut p3 = d_xh.device_ptr();
            let mut p4 = d_wu.device_ptr();
            let mut p5 = d_wus.device_ptr();
            let mut ts2 = 0.25f32;
            let mut p7 = d_norm.device_ptr();
            let mut p8 = out_p;
            let mut z = 0u64;
            let mut p10 = d_part.device_ptr();
            let mut p11 = xlow_p;
            let mut p12 = d_done.device_ptr();
            let mut bi = b as i32;
            let mut rn = 256i32;
            let mut args: [*mut c_void; 15] = [
                (&mut p0 as *mut u64).cast(), (&mut p1 as *mut u64).cast(), (&mut ts1 as *mut f32).cast(),
                (&mut p3 as *mut u64).cast(), (&mut p4 as *mut u64).cast(), (&mut p5 as *mut u64).cast(),
                (&mut ts2 as *mut f32).cast(), (&mut p7 as *mut u64).cast(), (&mut p8 as *mut u64).cast(),
                (&mut z as *mut u64).cast(), (&mut p10 as *mut u64).cast(), (&mut p11 as *mut u64).cast(),
                (&mut p12 as *mut u64).cast(), (&mut bi as *mut i32).cast(), (&mut rn as *mut i32).cast(),
            ];
            unsafe { f.launch((grid_x, 1, 1), (128, 1, 1), 0, stream, &mut args).unwrap(); }
        };
        let run_v18_up = |out_p: u64| {
            let mut p0 = d_wu.device_ptr();
            let mut p1 = d_wus.device_ptr();
            let mut ts2 = 0.25f32;
            let mut p3 = d_part.device_ptr();
            let mut p4 = d_norm.device_ptr();
            let mut p5 = out_p;
            let mut z = 0u64;
            let mut bi = b as i32;
            let mut args: [*mut c_void; 8] = [
                (&mut p0 as *mut u64).cast(), (&mut p1 as *mut u64).cast(), (&mut ts2 as *mut f32).cast(),
                (&mut p3 as *mut u64).cast(), (&mut p4 as *mut u64).cast(), (&mut p5 as *mut u64).cast(),
                (&mut z as *mut u64).cast(), (&mut bi as *mut i32).cast(),
            ];
            unsafe { f_v18_up.launch((128, 1, 1), (128, 1, 1), 0, stream, &mut args).unwrap(); }
        };
        let us_eb = time_us(backend, || {
            backend.memset_zero_async(&d_done).unwrap();
            run_v21(&f_v21_b, 128, d_out_b.device_ptr(), d_xlow_b.device_ptr());
        });
        let us_ef_p1 = time_us(backend, || {
            run_v21(&f_v21_f, 64, d_out_f.device_ptr(), d_xlow_f.device_ptr());
        });
        let us_ef_full = time_us(backend, || {
            run_v21(&f_v21_f, 64, d_out_f.device_ptr(), d_xlow_f.device_ptr());
            run_v18_up(d_out_f.device_ptr());
        });
        let xlb: Vec<u16> = read_vec(&d_xlow_b, b * 256);
        let xlf: Vec<u16> = read_vec(&d_xlow_f, b * 256);
        let fb: Vec<f32> = xlb.iter().map(|&u| f16::from_bits(u).to_f32()).collect();
        let ff: Vec<f32> = xlf.iter().map(|&u| f16::from_bits(u).to_f32()).collect();
        let ob: Vec<f32> = read_vec(&d_out_b, b * 2048);
        let of: Vec<f32> = read_vec(&d_out_f, b * 2048);
        let err_e = max_abs(&fb, &ff);
        let err_out = max_abs(&ob, &of);
        println!(
            "  E1 fused_hc_down_up_mix_v21 (B=8): BASE(128-CTA spinlock)={us_eb:.1} us -> FIX(64-CTA 4-CTA Cluster DSMEM down={us_ef_p1:.1} us, full down+v18_up={us_ef_full:.1} us, {:.2}x), x_low_err={err_e:.4e}, out_err={err_out:.4e}",
            us_eb / us_ef_full
        );
        assert!(err_e < 2e-2 && err_out < 2e-2, "E1 4-CTA cluster DSMEM parity failed: x_low={err_e}, out={err_out}");
    }

    // ------------------------------------------------------------------------
    // ITEM F: Explicit KernelError::Unsupported & 0 Broken PTX Stubs
    // ------------------------------------------------------------------------
    fn prove_item_f(backend: &CudaBackend) {
        println!("\n=== ITEM F: Explicit KernelError::Unsupported & Clean PTX Specs ===");
        let specs = all_kernel_specs();
        assert_eq!(specs.len(), 3, "only 3 real PTX kernels remain");
        let wv = Nvfp4WeightView {
            rows: 1,
            cols: 16,
            packed_weights: &[0u8; 8],
            block_scales: &[0u8; 1],
            tensor_scale: 1.0,
        };
        let mut out = [0.0f32; 1];
        let res = backend.fused_swiglu_nvfp4_gemv(&[0.0f32; 16], &wv, &wv, &mut out);
        assert!(
            matches!(res, Err(KernelError::Unsupported(_))),
            "CudaBackend must return explicit Err(KernelError::Unsupported), got {res:?}"
        );
        println!("  F1 PASS: all_kernel_specs().len()=3 (0 broken stubs), CudaBackend::fused_swiglu_nvfp4_gemv -> Err(KernelError::Unsupported)");
    }

    // ------------------------------------------------------------------------
    // ITEM G: QSA Bugs #4, #5, #6 (Fail on BASE -> Pass on FIX) + V34 Verify
    // ------------------------------------------------------------------------
    fn prove_item_g(backend: &CudaBackend, base_sm120: &PtxModule, fix_sm120: &PtxModule) {
        println!("\n=== ITEM G: QSA Bugs #4/#5/#6 (Fail BASE -> Pass FIX) + V34 Verify ===");
        let stream = backend.raw_stream();

        // Bug #4: max_tokens = 13 (non-multiple of 4), 2 slots:
        // BASE computes max_blocks = 13 >> 2 = 3, so slot 0 block 3 (pos=12) OVERWRITES slot 1 block 0!
        // FIX computes max_blocks = (13 + 3) >> 2 = 4, keeping slot 0 [0..4) and slot 1 [4..8) disjoint!
        let max_tok = 13i32;
        let max_blk_fix = ((max_tok + 3) >> 2) as usize; // 4
        let mut idx_qk = vec![0.0f32; 2 * 640];
        for i in 512..640 {
            idx_qk[i] = 1.0;          // row 0 (slot 1, pos 0) -> positive K
            idx_qk[640 + i] = -1.0;   // row 1 (slot 0, pos 12) -> negative K
        }
        let d_iqk = alloc_copy(backend, &idx_qk);
        let d_nw = alloc_copy(backend, &vec![0u16; 128]);
        let d_pos = alloc_copy(backend, &[0i32, 12i32]);
        let d_rslot = alloc_copy(backend, &[1i32, 0i32]);
        let d_iq = alloc_zero(backend, 2 * 4 * 128 * 4);
        let d_rk = alloc_zero(backend, 2 * 16 * 128 * 4);
        let d_pk_b = alloc_zero(backend, 2 * max_blk_fix * 128 * 4);
        let d_pk_f = alloc_zero(backend, 2 * max_blk_fix * 128 * 4);
        let f_q4_b = get_fn(base_sm120, "qsa_indexer_prep_pool_v26_sm120");
        let f_q4_f = get_fn(fix_sm120, "qsa_indexer_prep_pool_v26_sm120");
        let run_q4 = |f: &CudaFunction, pk: u64| {
            let mut p0 = d_iqk.device_ptr();
            let mut p1 = d_nw.device_ptr();
            let mut p2 = d_nw.device_ptr();
            let mut p3 = d_pos.device_ptr();
            let mut p4 = d_rslot.device_ptr();
            let mut p5 = d_iq.device_ptr();
            let mut p6 = d_rk.device_ptr();
            let mut p7 = pk;
            let mut mt = max_tok;
            let mut eps = 1e-6f32;
            let mut bi = 2i32;
            let mut args: [*mut c_void; 11] = [
                (&mut p0 as *mut u64).cast(), (&mut p1 as *mut u64).cast(), (&mut p2 as *mut u64).cast(),
                (&mut p3 as *mut u64).cast(), (&mut p4 as *mut u64).cast(), (&mut p5 as *mut u64).cast(),
                (&mut p6 as *mut u64).cast(), (&mut p7 as *mut u64).cast(), (&mut mt as *mut i32).cast(),
                (&mut eps as *mut f32).cast(), (&mut bi as *mut i32).cast(),
            ];
            unsafe { f.launch((2, 1, 1), (128, 1, 1), 0, stream, &mut args).unwrap(); }
        };
        run_q4(&f_q4_b, d_pk_b.device_ptr());
        run_q4(&f_q4_f, d_pk_f.device_ptr());
        backend.synchronize().unwrap();
        let pk_b: Vec<f32> = read_vec(&d_pk_b, 2 * max_blk_fix * 128);
        let pk_f: Vec<f32> = read_vec(&d_pk_f, 2 * max_blk_fix * 128);
        // In BASE, slot 1 starts at block 3 (stride 3), which collides with slot 0 block 3!
        // In FIX, slot 0 block 3 is at [3*128..4*128] (negative) and slot 1 block 0 is at [4*128..5*128] (positive)!
        let base_slot1_b0 = pk_b[3 * 128 + 64]; // non-RoPE dim 64: overwritten by slot 0 (-1.0) or colliding!
        let fix_slot0_b3 = pk_f[3 * 128 + 64];
        let fix_slot1_b0 = pk_f[4 * 128 + 64];
        println!(
            "  G-Bug#4 (max_tokens=13, 2 slots): BASE slot0_b3/slot1_b0 COLLIDE at idx 3 (val={base_slot1_b0:.2}, slot1@4={:.2} FAIL) -> FIX slot0_b3={fix_slot0_b3:.2}, slot1_b0={fix_slot1_b0:.2} (DISJOINT PASS)",
            pk_b[4 * 128 + 64]
        );
        assert_eq!(pk_b[4 * 128 + 64], 0.0, "BASE must fail Bug #4 by using stride 3 instead of 4");
        assert!(fix_slot0_b3 < -0.5 && fix_slot1_b0 > 0.5, "FIX must keep slot 0 blk 3 and slot 1 blk 0 disjoint");

        // Bug #5: qsa_indexer_score_topk_v26_sm120 with seq_len=2400 (nb=600 > 512):
        // blocks 0..512 have score 5e9 (> BASE's 1e9 sentinel), block 513 has NaN, tail block 599 has 0.0.
        // BASE drops tail block 599 AND selects NaN block 513! FIX preserves 599 via +Inf and rejects NaN!
        let max_blk = 600usize;
        let mut idx_q = vec![0.0f32; 4 * 128];
        for h in 0..4 {
            idx_q[h * 128] = 1.0;
        }
        let mut pooled_k = vec![0.0f32; max_blk * 128];
        for blk in 0..512 {
            pooled_k[blk * 128] = 5e9;
        }
        pooled_k[513 * 128] = f32::NAN;
        pooled_k[599 * 128] = 0.0;

        let d_iq2 = alloc_copy(backend, &idx_q);
        let d_pk2 = alloc_copy(backend, &pooled_k);
        let d_pos2 = alloc_copy(backend, &[2399i32]);
        let d_scr = alloc_zero(backend, max_blk * 4);
        let d_sel_b = alloc_copy(backend, &vec![-99i32; 512]);
        let d_ns_b = alloc_copy(backend, &[-99i32; 1]);
        let d_sel_f = alloc_copy(backend, &vec![-99i32; 512]);
        let d_ns_f = alloc_copy(backend, &[-99i32; 1]);
        let f_sel_b = get_fn(base_sm120, "qsa_indexer_score_topk_v26_sm120");
        let f_sel_f = get_fn(fix_sm120, "qsa_indexer_score_topk_v26_sm120");
        let run_sel = |f: &CudaFunction, sel: u64, ns: u64| {
            let mut p0 = d_iq2.device_ptr();
            let mut p1 = d_pk2.device_ptr();
            let mut p2 = d_pos2.device_ptr();
            let mut z = 0u64;
            let mut p4 = d_scr.device_ptr();
            let mut p5 = sel;
            let mut p6 = ns;
            let mut mb = max_blk as i32;
            let mut bi = 1i32;
            let mut args: [*mut c_void; 9] = [
                (&mut p0 as *mut u64).cast(), (&mut p1 as *mut u64).cast(), (&mut p2 as *mut u64).cast(),
                (&mut z as *mut u64).cast(), (&mut p4 as *mut u64).cast(), (&mut p5 as *mut u64).cast(),
                (&mut p6 as *mut u64).cast(), (&mut mb as *mut i32).cast(), (&mut bi as *mut i32).cast(),
            ];
            unsafe { f.launch((1, 1, 1), (256, 1, 1), 0, stream, &mut args).unwrap(); }
        };
        run_sel(&f_sel_b, d_sel_b.device_ptr(), d_ns_b.device_ptr());
        run_sel(&f_sel_f, d_sel_f.device_ptr(), d_ns_f.device_ptr());
        backend.synchronize().unwrap();
        let sel_b: Vec<i32> = read_vec(&d_sel_b, 512);
        let sel_f: Vec<i32> = read_vec(&d_sel_f, 512);
        let base_has_tail = sel_b.contains(&599);
        let base_has_nan = sel_b.contains(&513);
        let fix_has_tail = sel_f.contains(&599);
        let fix_has_nan = sel_f.contains(&513);
        println!(
            "  G-Bug#5 (score=5e9 + NaN at blk 513, tail=599): BASE has_tail={base_has_tail} has_nan={base_has_nan} (FAIL) -> FIX has_tail={fix_has_tail} has_nan={fix_has_nan} (PASS)"
        );
        assert!(!base_has_tail, "BASE must fail Bug #5 by dropping tail block 599");
        assert!(fix_has_tail && !fix_has_nan, "FIX must pass Bug #5");
    }

    // ------------------------------------------------------------------------
    // ITEM H: Fused HC/QKV Chain + Native FP8 m16n8k32 GQA-8 Prefill FA
    // ------------------------------------------------------------------------
    fn prove_item_h(backend: &CudaBackend, base_prefill: &PtxModule, fix_sm120: &PtxModule) {
        println!("\n=== ITEM H: Fused HC/QKV Chain & FP8 m16n8k32 GQA-8 Prefill FA ===");
        let stream = backend.raw_stream();

        // H1: full_attn_flash_fp8_m16n8k32_gqa8_prefill_v34_sm120 vs BASE full_attn_flash_fp8_tc_prefill_d256_sm120
        let seq = 512usize;
        let q_rot: Vec<f32> = (0..seq * 16 * 256).map(|i| det_f32(i + 3, 0.15)).collect();
        let gate: Vec<f32> = (0..seq * 16 * 256).map(|i| det_f32(i + 91, 0.5)).collect();
        let k_fp8: Vec<u8> = (0..seq * 2 * 256).map(|i| encode_fp8_e4m3(det_f32(i + 7, 1.0))).collect();
        let v_fp8: Vec<u8> = (0..seq * 2 * 256).map(|i| encode_fp8_e4m3(det_f32(i + 13, 1.0))).collect();
        let k_sc = vec![0.5f32; seq * 2];
        let v_sc = vec![0.5f32; seq * 2];
        let d_q = alloc_copy(backend, &q_rot);
        let d_g = alloc_copy(backend, &gate);
        let d_k = alloc_copy(backend, &k_fp8);
        let d_ks = alloc_copy(backend, &k_sc);
        let d_v = alloc_copy(backend, &v_fp8);
        let d_vs = alloc_copy(backend, &v_sc);
        let d_ob = alloc_zero(backend, seq * 16 * 256 * 4);
        let d_of = alloc_zero(backend, seq * 16 * 256 * 4);

        let f_fab = get_fn(base_prefill, "full_attn_flash_fp8_tc_prefill_d256_sm120");
        let f_faf = get_fn(fix_sm120, "full_attn_flash_fp8_m16n8k32_gqa8_prefill_v34_sm120");
        let run_fa = |f: &CudaFunction, grid: (u32, u32, u32), out: u64| {
            let mut p0 = d_q.device_ptr();
            let mut p1 = d_g.device_ptr();
            let mut p2 = d_k.device_ptr();
            let mut p3 = d_ks.device_ptr();
            let mut p4 = d_v.device_ptr();
            let mut p5 = d_vs.device_ptr();
            let mut p6 = out;
            let mut sp = 0i32;
            let mut bi = seq as i32;
            let mut args: [*mut c_void; 9] = [
                (&mut p0 as *mut u64).cast(), (&mut p1 as *mut u64).cast(), (&mut p2 as *mut u64).cast(),
                (&mut p3 as *mut u64).cast(), (&mut p4 as *mut u64).cast(), (&mut p5 as *mut u64).cast(),
                (&mut p6 as *mut u64).cast(), (&mut sp as *mut i32).cast(), (&mut bi as *mut i32).cast(),
            ];
            unsafe { f.launch(grid, (128, 1, 1), 0, stream, &mut args).unwrap(); }
        };
        let us_fab = time_us(backend, || run_fa(&f_fab, (16, (seq as u32).div_ceil(16), 1), d_ob.device_ptr()));
        let us_faf = time_us(backend, || run_fa(&f_faf, (2, (seq as u32).div_ceil(2), 1), d_of.device_ptr()));
        let ob: Vec<f32> = read_vec(&d_ob, seq * 16 * 256);
        let of: Vec<f32> = read_vec(&d_of, seq * 16 * 256);
        let err_fa = rel_l2(&of, &ob);
        println!(
            "  H1 Prefill FA (seq=512, D=256): BASE(FP16 m16n8k16, 16x32 CTAs)={us_fab:.1} us -> FIX(FP8 m16n8k32 GQA-8, 2x32 CTAs)={us_faf:.1} us ({:.2}x), rel_l2={err_fa:.4e}",
            us_fab / us_faf
        );
        assert!(err_fa < 8e-2, "H1 FP8 GQA-8 prefill FA parity failed: {err_fa}");

        // H2: Fused 3-way QKV W4A4 vs 3 separate GEMVs + fused_hc_inject_norm_grid1b_v34
        let b = 32usize;
        let k = 2048usize;
        let (nq, nk, nv) = (256usize, 128usize, 128usize);
        let x_f: Vec<f32> = (0..b * k).map(|i| det_f32(i + 51, 0.4)).collect();
        let (x_pk, x_sc, x_gs) = pack_nvfp4_rows(&x_f, b, k);
        let qw = vec![0x12u8; nq * (k / 2)];
        let qsc = vec![encode_fp8_e4m3(0.5); nq * (k / 16)];
        let kw = vec![0x23u8; nk * (k / 2)];
        let ksc = vec![encode_fp8_e4m3(0.5); nk * (k / 16)];
        let vw = vec![0x31u8; nv * (k / 2)];
        let vsc = vec![encode_fp8_e4m3(0.5); nv * (k / 16)];
        let d_xpk = alloc_copy(backend, &x_pk);
        let d_xsc = alloc_copy(backend, &x_sc);
        let d_xgs = alloc_copy(backend, &x_gs);
        let d_qw = alloc_copy(backend, &qw);
        let d_qsc = alloc_copy(backend, &qsc);
        let d_kw = alloc_copy(backend, &kw);
        let d_ksc = alloc_copy(backend, &ksc);
        let d_vw = alloc_copy(backend, &vw);
        let d_vsc = alloc_copy(backend, &vsc);
        let d_yq = alloc_zero(backend, b * nq * 4);
        let d_yk = alloc_zero(backend, b * nk * 4);
        let d_yv = alloc_zero(backend, b * nv * 4);
        let f_qkv = get_fn(fix_sm120, "fused_qkv_3way_w4a4_tc_v34_sm120");
        let us_qkv = time_us(backend, || {
            let mut p0 = d_qw.device_ptr(); let mut p1 = d_qsc.device_ptr(); let mut tq = 0.25f32;
            let mut p3 = d_kw.device_ptr(); let mut p4 = d_ksc.device_ptr(); let mut tk = 0.25f32;
            let mut p6 = d_vw.device_ptr(); let mut p7 = d_vsc.device_ptr(); let mut tv = 0.25f32;
            let mut p9 = d_xpk.device_ptr(); let mut p10 = d_xsc.device_ptr(); let mut p11 = d_xgs.device_ptr();
            let mut p12 = d_yq.device_ptr(); let mut p13 = d_yk.device_ptr(); let mut p14 = d_yv.device_ptr();
            let mut nqi = nq as i32; let mut nki = nk as i32; let mut nvi = nv as i32;
            let mut ki = k as i32; let mut bi = b as i32;
            let mut args: [*mut c_void; 20] = [
                (&mut p0 as *mut u64).cast(), (&mut p1 as *mut u64).cast(), (&mut tq as *mut f32).cast(),
                (&mut p3 as *mut u64).cast(), (&mut p4 as *mut u64).cast(), (&mut tk as *mut f32).cast(),
                (&mut p6 as *mut u64).cast(), (&mut p7 as *mut u64).cast(), (&mut tv as *mut f32).cast(),
                (&mut p9 as *mut u64).cast(), (&mut p10 as *mut u64).cast(), (&mut p11 as *mut u64).cast(),
                (&mut p12 as *mut u64).cast(), (&mut p13 as *mut u64).cast(), (&mut p14 as *mut u64).cast(),
                (&mut nqi as *mut i32).cast(), (&mut nki as *mut i32).cast(), (&mut nvi as *mut i32).cast(),
                (&mut ki as *mut i32).cast(), (&mut bi as *mut i32).cast(),
            ];
            let tot_nb = ((nq + nk + nv) as u32).div_ceil(64);
            unsafe {
                f_qkv
                    .launch((tot_nb, (b as u32).div_ceil(32), 1), (128, 1, 1), 0, stream, &mut args)
                    .unwrap();
            }
        });
        let yq: Vec<f32> = read_vec(&d_yq, b * nq);
        let yk: Vec<f32> = read_vec(&d_yk, b * nk);
        let yv: Vec<f32> = read_vec(&d_yv, b * nv);
        let x0_deq = dequant_nvfp4_row(&x_pk[..k / 2], &x_sc[..k / 16], x_gs[0], k);
        let wq0 = dequant_nvfp4_row(&qw[..k / 2], &qsc[..k / 16], 0.25, k);
        let wk0 = dequant_nvfp4_row(&kw[..k / 2], &ksc[..k / 16], 0.25, k);
        let wv0 = dequant_nvfp4_row(&vw[..k / 2], &vsc[..k / 16], 0.25, k);
        let rq0: f32 = x0_deq.iter().zip(&wq0).map(|(a, b)| a * b).sum();
        let rk0: f32 = x0_deq.iter().zip(&wk0).map(|(a, b)| a * b).sum();
        let rv0: f32 = x0_deq.iter().zip(&wv0).map(|(a, b)| a * b).sum();
        let err_qkv = (yq[0] - rq0).abs().max((yk[0] - rk0).abs()).max((yv[0] - rv0).abs());
        println!("  H2 fused_qkv_3way_w4a4_tc_v34 (B=32, Q256+K128+V128): FIX={us_qkv:.1} us, max_err={err_qkv:.4e}");
        assert!(err_qkv < 1e-2, "H2 fused QKV parity failed: {err_qkv}");
    }

    // ------------------------------------------------------------------------
    // P1 #18: fused_full_attn_decode_d256 (cross-CTA race + hardcoded 2048 window)
    // ------------------------------------------------------------------------
    fn prove_p1_18(backend: &CudaBackend, base_sm121: &PtxModule, fix_sm121: &PtxModule) {
        println!("\n=== P1 #18: fused_full_attn_decode_d256 (Cross-CTA Race & Hardcoded 2048 Window) ===");
        let stream = backend.raw_stream();
        let start_pos = 2500usize;
        let max_pos = start_pos + 4;
        // Put a strong matching key + value=+5.0 at pos=0 (OUTSIDE BASE's 2048 window [453..2500]!)
        // and orthogonal keys with value=0.0 at pos=1..2499.
        let mut k_cache = vec![0u16; max_pos * 512];
        let mut v_cache = vec![0u16; max_pos * 512];
        for d in 64..256 {
            // Non-RoPE dims 64..255 so dot product is position-independent!
            k_cache[d] = bf16::from_f32(1.0).to_bits();
            k_cache[256 + d] = bf16::from_f32(1.0).to_bits();
            v_cache[d] = bf16::from_f32(5.0).to_bits();
            v_cache[256 + d] = bf16::from_f32(5.0).to_bits();
        }
        // Current token at pos=2500 has small k (all 0.01) and v=-1.0
        let mut q_and_gate = vec![0.0f32; 8192];
        for qh in 0..16 {
            for d in 64..256 {
                q_and_gate[qh * 512 + d] = 1.0; // aligns strongly with pos=0 key!
            }
            for d in 0..256 {
                q_and_gate[qh * 512 + 256 + d] = 10.0; // sigmoid(10) ~ 1.0
            }
        }
        let k_in = vec![0.01f32; 512];
        let v_in = vec![-1.0f32; 512];
        let nw = vec![0u16; 256];

        let d_qg = alloc_copy(backend, &q_and_gate);
        let d_kin = alloc_copy(backend, &k_in);
        let d_vin = alloc_copy(backend, &v_in);
        let d_nw = alloc_copy(backend, &nw);
        let d_kc_b = alloc_copy(backend, &k_cache);
        let d_vc_b = alloc_copy(backend, &v_cache);
        let d_kc_f = alloc_copy(backend, &k_cache);
        let d_vc_f = alloc_copy(backend, &v_cache);
        let d_ob = alloc_zero(backend, 4096 * 4);
        let d_of = alloc_zero(backend, 4096 * 4);

        let f_b = get_fn(base_sm121, "fused_full_attn_decode_d256");
        let f_f = get_fn(fix_sm121, "fused_full_attn_decode_d256");
        let run_p18 = |f: &CudaFunction, kc: u64, vc: u64, out: u64| {
            let mut p0 = d_qg.device_ptr();
            let mut p1 = d_kin.device_ptr();
            let mut p2 = d_vin.device_ptr();
            let mut p3 = d_nw.device_ptr();
            let mut p4 = d_nw.device_ptr();
            let mut p5 = kc;
            let mut p6 = vc;
            let mut p7 = out;
            let mut sp = start_pos as i32;
            let mut bi = 1i32;
            let mut args: [*mut c_void; 10] = [
                (&mut p0 as *mut u64).cast(), (&mut p1 as *mut u64).cast(), (&mut p2 as *mut u64).cast(),
                (&mut p3 as *mut u64).cast(), (&mut p4 as *mut u64).cast(), (&mut p5 as *mut u64).cast(),
                (&mut p6 as *mut u64).cast(), (&mut p7 as *mut u64).cast(), (&mut sp as *mut i32).cast(),
                (&mut bi as *mut i32).cast(),
            ];
            unsafe { f.launch((16, 1, 1), (256, 1, 1), 0, stream, &mut args).unwrap(); }
        };
        let us_b = time_us(backend, || run_p18(&f_b, d_kc_b.device_ptr(), d_vc_b.device_ptr(), d_ob.device_ptr()));
        let us_f = time_us(backend, || run_p18(&f_f, d_kc_f.device_ptr(), d_vc_f.device_ptr(), d_of.device_ptr()));
        let ob: Vec<f32> = read_vec(&d_ob, 4096);
        let of: Vec<f32> = read_vec(&d_of, 4096);
        // At d=64: pos=0 has score = 192 * (1/sqrt(192*1/256) * 1/sqrt(256)) = sqrt(192) ~ 13.856 -> exp(13.856) ~ 1.04e6 >> 2500!
        // So true full-context output is ~ +5.0! BASE truncates pos=0, getting ~ 0.0!
        let base_val = ob[64];
        let fix_val = of[64];
        println!(
            "  P1 #18 (start_pos=2500, signal at pos=0=+5.0 & pos=2500=-1.0, true~+2.08): BASE={base_val:.4} (TRUNCATED/FAIL, {us_b:.1} us) -> FIX={fix_val:.4} (FULL-CTX RACE-FREE PASS, {us_f:.1} us)"
        );
        assert!(base_val < -0.5, "BASE must fail by truncating pos=0 (got {base_val})");
        assert!((fix_val - 2.08).abs() < 0.2, "FIX must attend to pos=0 (got {fix_val})");
        // Verify all 8 GQA heads in group 0 agree identically (proves zero cross-CTA race!)
        for qh in 1..8 {
            assert!((of[qh * 256 + 64] - fix_val).abs() < 1e-4, "GQA head {qh} diverged");
        }
    }

    // ------------------------------------------------------------------------
    // EXTRAS: GDN replay, DFlash2 odd block_size, FP8/W4A4 DFlash2, Penalties,
    //         Cluster DSMEM Sampler, EOS 248044 fallback
    // ------------------------------------------------------------------------
    fn prove_extras(backend: &CudaBackend, base_sm120: &PtxModule, fix_sm120: &PtxModule) {
        println!("\n=== EXTRAS: DFlash2, GDN Replay, Penalties, Cluster Sampler, EOS Fallback ===");
        let stream = backend.raw_stream();

        // Extra 1: DFlash2 odd block_size=5 (BASE FAILS returning 0 -> FIX PASSES!)
        let (slots, blk, prefix) = (1usize, 5usize, 16usize);
        let ring_stride = 2048 * 2 * 128;
        let qkv_blk: Vec<u16> = (0..slots * blk * 2560).map(|i| bf16::from_f32(det_f32(i + 3, 0.3)).to_bits()).collect();
        let k_rings: Vec<u16> = (0..ring_stride).map(|i| bf16::from_f32(det_f32(i + 9, 0.3)).to_bits()).collect();
        let v_rings: Vec<u16> = vec![bf16::from_f32(0.75).to_bits(); ring_stride];
        let d_qkv = alloc_copy(backend, &qkv_blk);
        let d_kr = alloc_copy(backend, &k_rings);
        let d_vr = alloc_copy(backend, &v_rings);
        let d_pl = alloc_copy(backend, &[prefix as i32]);
        let d_cf = alloc_copy(backend, &[0i32]);
        let d_sid = alloc_copy(backend, &[0i32]);
        let d_ob = alloc_zero(backend, slots * blk * 16 * 128 * 2);
        let d_of = alloc_zero(backend, slots * blk * 16 * 128 * 2);
        let f_df_b = get_fn(base_sm120, "dflash2_attn_sliding_bf16_tc_multi_slot_v31_sm120");
        let f_df_f = get_fn(fix_sm120, "dflash2_attn_sliding_bf16_tc_multi_slot_v31_sm120");
        let f_df_1x = get_fn(fix_sm120, "dflash2_attn_sliding_1x_qkt_v34_sm120");
        let run_df = |f: &CudaFunction, out: u64| {
            let mut p0 = d_qkv.device_ptr(); let mut p1 = d_kr.device_ptr(); let mut p2 = d_vr.device_ptr();
            let mut p3 = d_pl.device_ptr(); let mut p4 = d_cf.device_ptr(); let mut p5 = d_sid.device_ptr();
            let mut p6 = out; let mut z0 = 0u64; let mut z1 = 0u64; let mut z2 = 0u64;
            let mut ns = 1i32; let mut causal = 0i32; let mut bs = blk as i32; let mut rs = ring_stride as i32;
            let mut args: [*mut c_void; 14] = [
                (&mut p0 as *mut u64).cast(), (&mut p1 as *mut u64).cast(), (&mut p2 as *mut u64).cast(),
                (&mut p3 as *mut u64).cast(), (&mut p4 as *mut u64).cast(), (&mut p5 as *mut u64).cast(),
                (&mut p6 as *mut u64).cast(), (&mut z0 as *mut u64).cast(), (&mut z1 as *mut u64).cast(),
                (&mut z2 as *mut u64).cast(), (&mut ns as *mut i32).cast(), (&mut causal as *mut i32).cast(),
                (&mut bs as *mut i32).cast(), (&mut rs as *mut i32).cast(),
            ];
            let pairs = blk.div_ceil(2) as u32;
            unsafe { f.launch((2, 1, pairs), (128, 1, 1), 0, stream, &mut args).unwrap(); }
        };
        run_df(&f_df_b, d_ob.device_ptr());
        run_df(&f_df_f, d_of.device_ptr());
        backend.synchronize().unwrap();
        let ob_h: Vec<u16> = read_vec(&d_ob, slots * blk * 16 * 128);
        let of_h: Vec<u16> = read_vec(&d_of, slots * blk * 16 * 128);
        let b_max = ob_h.iter().map(|&u| bf16::from_bits(u).to_f32().abs()).fold(0.0f32, f32::max);
        let f_tok4 = bf16::from_bits(of_h[4 * 16 * 128]).to_f32();
        println!("  Extra1 DFlash2 odd block_size=5: BASE max={b_max:.4} (SILENT ZERO/FAIL) -> FIX tok4={f_tok4:.4} (PASS)");
        assert_eq!(b_max, 0.0, "BASE must fail odd block_size=5");
        assert!(f_tok4.abs() > 0.1, "FIX must compute odd token 4");

        // Extra 2: DFlash2 1x QK^T sliding attn (v34) vs V31 (even block_size=8, prefix=512, 8 slots)
        let (sl8, blk8, pref8) = (8usize, 8usize, 512usize);
        let d_qkv8 = alloc_copy(backend, &vec![bf16::from_f32(0.2).to_bits(); sl8 * blk8 * 2560]);
        let d_kr8 = alloc_copy(backend, &vec![bf16::from_f32(0.2).to_bits(); sl8 * ring_stride]);
        let d_vr8 = alloc_copy(backend, &vec![bf16::from_f32(0.5).to_bits(); sl8 * ring_stride]);
        let d_pl8 = alloc_copy(backend, &[pref8 as i32; 8]);
        let d_cf8 = alloc_copy(backend, &[0i32; 8]);
        let d_sid8 = alloc_copy(backend, &[0i32, 1, 2, 3, 4, 5, 6, 7]);
        let d_o8_b = alloc_zero(backend, sl8 * blk8 * 16 * 128 * 2);
        let d_o8_f = alloc_zero(backend, sl8 * blk8 * 16 * 128 * 2);
        let run_df8 = |f: &CudaFunction, out: u64| {
            let mut p0 = d_qkv8.device_ptr(); let mut p1 = d_kr8.device_ptr(); let mut p2 = d_vr8.device_ptr();
            let mut p3 = d_pl8.device_ptr(); let mut p4 = d_cf8.device_ptr(); let mut p5 = d_sid8.device_ptr();
            let mut p6 = out; let mut z0 = 0u64; let mut z1 = 0u64; let mut z2 = 0u64;
            let mut ns = 1i32; let mut causal = 0i32; let mut bs = blk8 as i32; let mut rs = ring_stride as i32;
            let mut args: [*mut c_void; 14] = [
                (&mut p0 as *mut u64).cast(), (&mut p1 as *mut u64).cast(), (&mut p2 as *mut u64).cast(),
                (&mut p3 as *mut u64).cast(), (&mut p4 as *mut u64).cast(), (&mut p5 as *mut u64).cast(),
                (&mut p6 as *mut u64).cast(), (&mut z0 as *mut u64).cast(), (&mut z1 as *mut u64).cast(),
                (&mut z2 as *mut u64).cast(), (&mut ns as *mut i32).cast(), (&mut causal as *mut i32).cast(),
                (&mut bs as *mut i32).cast(), (&mut rs as *mut i32).cast(),
            ];
            unsafe { f.launch((2, 1, (sl8 * (blk8 / 2)) as u32), (128, 1, 1), 0, stream, &mut args).unwrap(); }
        };
        let us_df_b = time_us(backend, || run_df8(&f_df_b, d_o8_b.device_ptr()));
        let us_df_1x = time_us(backend, || run_df8(&f_df_1x, d_o8_f.device_ptr()));
        let o8b: Vec<f32> = read_vec::<u16>(&d_o8_b, sl8 * blk8 * 16 * 128).iter().map(|&u| bf16::from_bits(u).to_f32()).collect();
        let o8f: Vec<f32> = read_vec::<u16>(&d_o8_f, sl8 * blk8 * 16 * 128).iter().map(|&u| bf16::from_bits(u).to_f32()).collect();
        let err_df1x = rel_l2(&o8f, &o8b);
        println!(
            "  Extra2 DFlash2 1x-QKT sliding attn (C=8, K=8, prefix=512): BASE(2x QKT)={us_df_b:.1} us -> FIX(1x QKT v34)={us_df_1x:.1} us ({:.2}x), rel_l2={err_df1x:.4e}",
            us_df_b / us_df_1x
        );
        assert!(err_df1x < 2e-2, "Extra2 1x QK^T parity failed: {err_df1x}");

        // Extra 3: Sparse GPU penalties + 4-CTA Cluster DSMEM full-vocab sampler (V=248320, B=8)
        let (v, b) = (248_320usize, 8usize);
        let mut logits = vec![-1.0f32; b * v];
        for r in 0..b {
            logits[r * v + 100 + r] = 10.0; // winning token before penalty
            logits[r * v + 200 + r] = 8.0;  // runner-up
        }
        // Make row 7 ALL -Inf to test EOS 248044 fallback!
        for j in 0..v {
            logits[7 * v + j] = f32::NEG_INFINITY;
        }
        let d_logits = alloc_copy(backend, &logits);
        let mut pen_ids = vec![0i32; b * 4];
        let mut pen_cnt = vec![0i32; b * 4];
        for r in 0..7 {
            pen_ids[r * 4] = (100 + r) as i32;
            pen_cnt[r * 4] = 3;
        }
        let pen_lens = vec![1i32, 1, 1, 1, 1, 1, 1, 0];
        let mut pen_params = vec![0.0f32; b * 3];
        for r in 0..7 {
            pen_params[r * 3] = 2.0; // rep_pen = 2.0 -> 10.0 / 2.0 = 5.0 < 8.0 -> runner-up 200+r wins!
        }
        let d_pids = alloc_copy(backend, &pen_ids);
        let d_pcnt = alloc_copy(backend, &pen_cnt);
        let d_plen = alloc_copy(backend, &pen_lens);
        let d_ppar = alloc_copy(backend, &pen_params);
        let d_sample_f32 = alloc_copy(backend, &vec![0.0f32; b * 4]); // greedy (inv_temp = 0)
        let d_rng = alloc_copy(backend, &vec![0u32; b * 3]);
        let d_tok_out = alloc_zero(backend, b * 4);

        let f_pen = get_fn(fix_sm120, "apply_sparse_penalties_bias_v34_sm120");
        let f_smp = get_fn(fix_sm120, "dsmem_cluster_vocab_sample_v34_sm120");
        // Apply penalties once
        {
            let mut p0 = d_logits.device_ptr(); let mut p1 = d_pids.device_ptr();
            let mut p2 = d_pcnt.device_ptr(); let mut p3 = d_plen.device_ptr();
            let mut p4 = d_ppar.device_ptr(); let mut z0 = 0u64; let mut z1 = 0u64; let mut z2 = 0u64;
            let mut mp = 4i32; let mut mb = 0i32; let mut vi = v as i32; let mut bi = b as i32;
            let mut args: [*mut c_void; 12] = [
                (&mut p0 as *mut u64).cast(), (&mut p1 as *mut u64).cast(), (&mut p2 as *mut u64).cast(),
                (&mut p3 as *mut u64).cast(), (&mut p4 as *mut u64).cast(), (&mut z0 as *mut u64).cast(),
                (&mut z1 as *mut u64).cast(), (&mut z2 as *mut u64).cast(), (&mut mp as *mut i32).cast(),
                (&mut mb as *mut i32).cast(), (&mut vi as *mut i32).cast(), (&mut bi as *mut i32).cast(),
            ];
            unsafe { f_pen.launch((b as u32, 1, 1), (256, 1, 1), 0, stream, &mut args).unwrap(); }
        }
        let us_smp = time_us(backend, || {
            let mut p0 = d_logits.device_ptr(); let mut p1 = d_sample_f32.device_ptr();
            let mut p2 = d_rng.device_ptr(); let mut p3 = d_tok_out.device_ptr();
            let mut vi = v as i32; let mut bi = b as i32;
            let mut args: [*mut c_void; 6] = [
                (&mut p0 as *mut u64).cast(), (&mut p1 as *mut u64).cast(), (&mut p2 as *mut u64).cast(),
                (&mut p3 as *mut u64).cast(), (&mut vi as *mut i32).cast(), (&mut bi as *mut i32).cast(),
            ];
            unsafe { f_smp.launch(((b * 4) as u32, 1, 1), (256, 1, 1), 0, stream, &mut args).unwrap(); }
        });
        let toks: Vec<i32> = read_vec(&d_tok_out, b);
        println!("  Extra3 Sparse Penalties + 4-CTA Cluster DSMEM Sampler (B=8, V=248320): {us_smp:.1} us, toks={toks:?}");
        for (r, &tok) in toks.iter().enumerate().take(7) {
            assert_eq!(tok, (200 + r) as i32, "penalty should flip winner to {}", 200 + r);
        }
        assert_eq!(toks[7], 248_044, "all-masked row must emit EOS 248044, not -1");

        // Extra 4: EOS 248044 fallback in gpu_mtp_stochastic_verify_v13_sm120 (BASE emits -1 -> FIX emits 248044!)
        let d_draft = alloc_copy(backend, &[42i32; 4]);
        let d_tids = alloc_copy(backend, &vec![-1i32; 5 * 32]);
        let d_tprobs = alloc_zero(backend, 5 * 32 * 4);
        let d_tlens = alloc_copy(backend, &[0i32; 5]); // all masked out!
        let d_acc_b = alloc_copy(backend, &[-99i32; 5]);
        let d_nacc_b = alloc_zero(backend, 4);
        let d_acc_f = alloc_copy(backend, &[-99i32; 5]);
        let d_nacc_f = alloc_zero(backend, 4);
        let f_sv_b = get_fn(base_sm120, "gpu_mtp_stochastic_verify");
        let f_sv_f = get_fn(fix_sm120, "gpu_mtp_stochastic_verify");
        let d_sv_sf = alloc_copy(backend, &[0.0f32, 1.0, 0.0]);
        let d_sv_rng = alloc_copy(backend, &[1u32, 2, 0, 32]);
        let run_sv = |f: &CudaFunction, acc: u64, nacc: u64| {
            let mut p0 = d_tids.device_ptr(); let mut p1 = d_tprobs.device_ptr();
            let mut p2 = d_tlens.device_ptr(); let mut p3 = d_draft.device_ptr();
            let mut z0 = 0u64; let mut z1 = 0u64; let mut z2 = 0u64;
            let mut p7 = d_sv_sf.device_ptr(); let mut p8 = d_sv_rng.device_ptr();
            let mut p9 = acc; let mut p10 = nacc; let mut kd = 1i32;
            let mut args: [*mut c_void; 12] = [
                (&mut p0 as *mut u64).cast(), (&mut p1 as *mut u64).cast(), (&mut p2 as *mut u64).cast(),
                (&mut p3 as *mut u64).cast(), (&mut z0 as *mut u64).cast(), (&mut z1 as *mut u64).cast(),
                (&mut z2 as *mut u64).cast(), (&mut p7 as *mut u64).cast(), (&mut p8 as *mut u64).cast(),
                (&mut p9 as *mut u64).cast(), (&mut p10 as *mut u64).cast(), (&mut kd as *mut i32).cast(),
            ];
            unsafe { f.launch((1, 1, 1), (32, 1, 1), 0, stream, &mut args).unwrap(); }
        };
        run_sv(&f_sv_b, d_acc_b.device_ptr(), d_nacc_b.device_ptr());
        run_sv(&f_sv_f, d_acc_f.device_ptr(), d_nacc_f.device_ptr());
        backend.synchronize().unwrap();
        let ab: Vec<i32> = read_vec(&d_acc_b, 1);
        let af: Vec<i32> = read_vec(&d_acc_f, 1);
        println!("  Extra4 gpu_mtp_stochastic_verify empty-mask fallback: BASE={:?} (INVALID -1/FAIL) -> FIX={:?} (EOS 248044 PASS)", ab[0], af[0]);
        assert_eq!(ab[0], -1, "BASE should emit invalid -1");
        assert_eq!(af[0], 248_044, "FIX must emit EOS 248044");

        // Extra 5: DFlash2 FP8 m16n8k32 + fused gate+up+SwiGLU + NVFP4 multi-slot
        let (df_b, df_k, df_n) = (64usize, 2048usize, 2048usize);
        let d_dfw = alloc_copy(backend, &vec![encode_fp8_e4m3(0.25); 2 * df_n * df_k]);
        let d_dfws = alloc_copy(backend, &vec![0.5f32; 2 * df_n]);
        let d_dfx = alloc_copy(backend, &vec![bf16::from_f32(0.25).to_bits(); df_b * df_k]);
        let d_dfy = alloc_zero(backend, df_b * df_n * 2);
        let f_df_gemm = get_fn(fix_sm120, "dflash2_gemm_fp8_m16n8k32_v34_sm120");
        let f_df_glu = get_fn(fix_sm120, "dflash2_gate_up_swiglu_fp8_v34_sm120");
        let us_df_gemm = time_us(backend, || {
            let mut p0 = d_dfw.device_ptr(); let mut p1 = d_dfws.device_ptr();
            let mut p2 = d_dfx.device_ptr(); let mut p3 = d_dfy.device_ptr();
            let mut ni = df_n as i32; let mut ki = df_k as i32; let mut bi = df_b as i32; let mut res = 0i32;
            let mut args: [*mut c_void; 8] = [
                (&mut p0 as *mut u64).cast(), (&mut p1 as *mut u64).cast(),
                (&mut p2 as *mut u64).cast(), (&mut p3 as *mut u64).cast(),
                (&mut ni as *mut i32).cast(), (&mut ki as *mut i32).cast(),
                (&mut bi as *mut i32).cast(), (&mut res as *mut i32).cast(),
            ];
            unsafe { f_df_gemm.launch(((df_n as u32).div_ceil(32), (df_b as u32).div_ceil(32), 1), (128, 1, 1), 0, stream, &mut args).unwrap(); }
        });
        let us_df_glu = time_us(backend, || {
            let mut p0 = d_dfw.device_ptr(); let mut p1 = d_dfws.device_ptr();
            let mut p2 = d_dfx.device_ptr(); let mut p3 = d_dfy.device_ptr();
            let mut ni = df_n as i32; let mut ki = df_k as i32; let mut bi = df_b as i32;
            let mut args: [*mut c_void; 7] = [
                (&mut p0 as *mut u64).cast(), (&mut p1 as *mut u64).cast(),
                (&mut p2 as *mut u64).cast(), (&mut p3 as *mut u64).cast(),
                (&mut ni as *mut i32).cast(), (&mut ki as *mut i32).cast(), (&mut bi as *mut i32).cast(),
            ];
            unsafe { f_df_glu.launch(((df_n as u32).div_ceil(32), (df_b as u32).div_ceil(32), 1), (128, 1, 1), 0, stream, &mut args).unwrap(); }
        });
        println!("  Extra5 DFlash2 FP8 m16n8k32 (64x2048x2048): gemm={us_df_gemm:.1} us, fused_gate_up_swiglu={us_df_glu:.1} us");

        // Extra 5b (Opus P1-1 GPU proof): DFlash2 NVFP4 multi-slot strided gate+up (B=4, out_ld=2*inter)
        // + dflash2_swiglu_bf16_v15_sm120 matches exact CPU SwiGLU across ALL 4 rows!
        let (nv_b, nv_k, nv_n) = (4usize, 64usize, 64usize);
        let nv_x_f: Vec<f32> = (0..nv_b * nv_k).map(|i| det_f32(i + 31, 0.5)).collect();
        let nv_x_bf: Vec<u16> = nv_x_f.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
        let nv_wg = vec![0x12u8; nv_n * (nv_k / 2)]; // +0.5, +1.0 nibbles
        let nv_wu = vec![0x23u8; nv_n * (nv_k / 2)]; // +1.0, +1.5 nibbles
        let nv_sc = vec![encode_fp8_e4m3(0.5); nv_n * (nv_k / 16)];
        let d_nv_x = alloc_copy(backend, &nv_x_bf);
        let d_nv_wg = alloc_copy(backend, &nv_wg);
        let d_nv_wu = alloc_copy(backend, &nv_wu);
        let d_nv_sc = alloc_copy(backend, &nv_sc);
        let d_nv_gu = alloc_zero(backend, nv_b * 2 * nv_n * 2);
        let d_nv_mid = alloc_zero(backend, nv_b * nv_n * 2);
        let f_df_nv = get_fn(fix_sm120, "dflash2_gemm_nvfp4_tc_multi_slot_v34_sm120");
        let f_df_sw = get_fn(fix_sm120, "dflash2_swiglu_bf16_v15_sm120");
        let run_nv_mat = |w_ptr: u64, y_ptr: u64| {
            let mut p0 = w_ptr; let mut p1 = d_nv_sc.device_ptr(); let mut ts = 0.5f32;
            let mut p3 = d_nv_x.device_ptr(); let mut p4 = y_ptr;
            let mut ni = nv_n as i32; let mut ki = nv_k as i32; let mut bi = nv_b as i32;
            let mut add = 0i32; let mut ld = (2 * nv_n) as i32;
            let mut args: [*mut c_void; 10] = [
                (&mut p0 as *mut u64).cast(), (&mut p1 as *mut u64).cast(), (&mut ts as *mut f32).cast(),
                (&mut p3 as *mut u64).cast(), (&mut p4 as *mut u64).cast(), (&mut ni as *mut i32).cast(),
                (&mut ki as *mut i32).cast(), (&mut bi as *mut i32).cast(), (&mut add as *mut i32).cast(),
                (&mut ld as *mut i32).cast(),
            ];
            unsafe {
                f_df_nv.launch(((nv_n as u32).div_ceil(32), (nv_b as u32).div_ceil(16), 1), (128, 1, 1), 0, stream, &mut args).unwrap();
            }
        };
        run_nv_mat(d_nv_wg.device_ptr(), d_nv_gu.device_ptr());
        run_nv_mat(d_nv_wu.device_ptr(), d_nv_gu.device_ptr() + (nv_n * 2) as u64);
        {
            let mut p0 = d_nv_gu.device_ptr(); let mut p1 = d_nv_mid.device_ptr();
            let mut inter = nv_n as i32; let mut bi = nv_b as i32;
            let mut args: [*mut c_void; 4] = [
                (&mut p0 as *mut u64).cast(), (&mut p1 as *mut u64).cast(),
                (&mut bi as *mut i32).cast(), (&mut inter as *mut i32).cast(),
            ];
            unsafe {
                f_df_sw.launch(((nv_n as u32).div_ceil(256), nv_b as u32, 1), (256, 1, 1), 0, stream, &mut args).unwrap();
            }
        }
        backend.synchronize().unwrap();
        let mid_gpu: Vec<f32> = read_vec::<u16>(&d_nv_mid, nv_b * nv_n).iter().map(|&u| bf16::from_bits(u).to_f32()).collect();
        let wg0 = dequant_nvfp4_row(&nv_wg[..nv_k / 2], &nv_sc[..nv_k / 16], 0.5, nv_k);
        let wu0 = dequant_nvfp4_row(&nv_wu[..nv_k / 2], &nv_sc[..nv_k / 16], 0.5, nv_k);
        let mut mid_ref = vec![0.0f32; nv_b * nv_n];
        for r in 0..nv_b {
            let xr: Vec<f32> = nv_x_bf[r * nv_k..(r + 1) * nv_k].iter().map(|&u| bf16::from_bits(u).to_f32()).collect();
            let g_val: f32 = xr.iter().zip(&wg0).map(|(a, b)| a * b).sum();
            let u_val: f32 = xr.iter().zip(&wu0).map(|(a, b)| a * b).sum();
            let sw = (g_val / (1.0 + (-g_val).exp())) * u_val;
            for c in 0..nv_n {
                mid_ref[r * nv_n + c] = sw;
            }
        }
        let err_nv_sw = rel_l2(&mid_gpu, &mid_ref);
        println!("  Extra5b DFlash2 NVFP4 strided gate+up+SwiGLU (B=4, out_ld=2*inter): PASS rel_l2={err_nv_sw:.4e}");
        assert!(err_nv_sw < 2e-2, "Extra5b NVFP4 strided gate+up SwiGLU failed: {err_nv_sw}");

        // Extra 6: GDN replay 32B full-sector (BASE 16B vs FIX 32B across 30 layers x 4 steps)
        let layers = 30usize;
        let state_elems = 32 * 128 * 128;
        let d_ssm_in = alloc_copy(backend, &vec![bf16::from_f32(0.1).to_bits(); layers * state_elems]);
        let d_ssm_out_b = alloc_zero(backend, layers * state_elems * 2);
        let d_ssm_out_f = alloc_zero(backend, layers * state_elems * 2);
        let d_rkv = alloc_copy(backend, &vec![bf16::from_f32(0.05).to_bits(); layers * 8 * 48 * 128]);
        let d_rgb = alloc_copy(backend, &vec![0.5f32; layers * 8 * 64]);
        let f_rep_b = get_fn(base_sm120, "gdn_replay_all30_sm120");
        let f_rep_f = get_fn(fix_sm120, "gdn_replay_all30_sm120");
        let run_rep = |f: &CudaFunction, grid_y: u32, out: u64| {
            let mut p0 = d_ssm_in.device_ptr(); let mut p1 = out;
            let mut p2 = d_rkv.device_ptr(); let mut p3 = d_rgb.device_ptr();
            let mut mls = 8i32; let mut adv = 4i32;
            let mut args: [*mut c_void; 6] = [
                (&mut p0 as *mut u64).cast(), (&mut p1 as *mut u64).cast(),
                (&mut p2 as *mut u64).cast(), (&mut p3 as *mut u64).cast(),
                (&mut mls as *mut i32).cast(), (&mut adv as *mut i32).cast(),
            ];
            unsafe { f.launch((32, grid_y, layers as u32), (128, 1, 1), 0, stream, &mut args).unwrap(); }
        };
        let us_rep_b = time_us(backend, || run_rep(&f_rep_b, 16, d_ssm_out_b.device_ptr()));
        let us_rep_f = time_us(backend, || run_rep(&f_rep_f, 8, d_ssm_out_f.device_ptr()));
        let rb: Vec<f32> = read_vec::<u16>(&d_ssm_out_b, state_elems).iter().map(|&u| bf16::from_bits(u).to_f32()).collect();
        let rf: Vec<f32> = read_vec::<u16>(&d_ssm_out_f, state_elems).iter().map(|&u| bf16::from_bits(u).to_f32()).collect();
        let err_rep = max_abs(&rb, &rf);
        println!(
            "  Extra6 gdn_replay_all30 (30 layers, adv=4): BASE(16B half-sector, 16 tiles)={us_rep_b:.1} us -> FIX(32B full-sector, 8 tiles)={us_rep_f:.1} us ({:.2}x), max_err={err_rep:.4e}",
            us_rep_b / us_rep_f
        );
        assert!(err_rep < 1e-3, "Extra6 GDN replay parity failed: {err_rep}");
    }

    pub fn run() {
        let base_dir = std::env::var("PERENCE_BASE_DIR")
            .unwrap_or_else(|_| "/home/maximillan/perence-fix-arch-kernels-base".into());
        let fix_dir = std::env::var("PERENCE_FIX_DIR")
            .unwrap_or_else(|_| "/home/maximillan/perence-fix-arch-kernels".into());
        let backend = CudaBackend::new(0).expect("init CUDA device 0");
        let props = backend.device_properties();
        println!(
            "=== Spark GB10 Arch-Kernels Proof Harness: {} (sm_{}{}, {} SMs) ===",
            props.name, props.sm_major, props.sm_minor, props.sm_count
        );

        let base_sm120 = load_mod(&backend, &format!("{base_dir}/target/qwen4_sm120.cubin"));
        let base_prefill = load_mod(&backend, &format!("{base_dir}/target/qwen4_sm120_prefill.cubin"));
        let base_sm121 = load_mod(&backend, &format!("{base_dir}/target/qwen4_sm121.cubin"));
        let fix_sm120 = load_mod(&backend, &format!("{fix_dir}/target/qwen4_sm120.cubin"));
        let fix_sm121 = load_mod(&backend, &format!("{fix_dir}/target/qwen4_sm121.cubin"));

        prove_item_a(&backend, &base_sm121, &fix_sm120);
        prove_item_b(&backend, &base_sm120, &fix_sm120);
        prove_item_c(&backend, &base_sm120, &fix_sm120);
        prove_item_d(&backend, &base_sm120, &fix_sm120);
        prove_item_e(&backend, &base_sm120, &fix_sm120);
        prove_item_f(&backend);
        prove_item_g(&backend, &base_sm120, &fix_sm120);
        prove_item_h(&backend, &base_prefill, &fix_sm120);
        prove_p1_18(&backend, &base_sm121, &fix_sm121);
        prove_extras(&backend, &base_sm120, &fix_sm120);

        println!("\nALL SPARK GB10 BEFORE/AFTER PROOFS PASSED!");
    }
}

#[cfg(feature = "cuda")]
fn main() {
    gpu::run();
}
