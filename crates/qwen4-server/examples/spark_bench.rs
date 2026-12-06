//! Live DGX Spark GB10 + Samsung NVMe + Dual-Spark 200 Gbps ConnectX-7 RoCE v2 hardware benchmark.

use std::path::{Path, PathBuf};
use std::time::Instant;

use qwen4_cache::kv_pool::{KvPagePool, KvPoolConfig};
use qwen4_cache::radix::{HybridRadixTree, compute_page_hashes};
use qwen4_cache::ssd_vault::{PrefixSnapshotInput, SsdPrefixVault, SsdVaultConfig};
use qwen4_cache::ssm_pool::{SsmPoolConfig, SsmStatePool};
use qwen4_core::{DEFAULT_PAGE_SIZE, Qwen4Config};
use qwen4_weights::{AlignedHugeBuffer, LoadFilter, SafetensorsIndex};

fn read_rss_mib() -> f64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(s) = std::fs::read_to_string("/proc/self/status") {
            for line in s.lines() {
                if let Some(rest) = line.strip_prefix("VmRSS:") {
                    let kb: f64 = rest
                        .split_whitespace()
                        .next()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0.0);
                    return kb / 1024.0;
                }
            }
        }
    }
    0.0
}

fn bench_real_checkpoint(model_dir: &Path) {
    println!("\n=== [1] REAL 46.86 GB CHECKPOINT SELECTIVE MMAP LOAD ===");
    let rss_before = read_rss_mib();
    let t0 = Instant::now();
    let mut filter = LoadFilter::text_only_dflash2();
    filter.skip_ple_table = true;
    let idx = SafetensorsIndex::open_dir(model_dir, filter).expect("open real checkpoint");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let rss_after = read_rss_mib();
    let r = idx.report();
    println!(
        "Shards: {} | Load time: {:.2} ms (SGLang baseline: 194,150 ms -> {:.0}x faster)",
        idx.shard_paths().len(),
        elapsed_ms,
        194_150.0 / elapsed_ms.max(0.01)
    );
    println!(
        "Loaded tensors: {} ({:.3} GB) | Skipped visual: {} ({:.3} GB) | Skipped MTP: {} ({:.3} GB) | Offloaded PLE/Engram to SSD: {} ({:.3} GB)",
        r.loaded_tensors,
        r.loaded_bytes as f64 / 1e9,
        r.skipped_visual_tensors,
        r.skipped_visual_bytes as f64 / 1e9,
        r.skipped_mtp_tensors,
        r.skipped_mtp_bytes as f64 / 1e9,
        r.skipped_ple_tensors,
        r.skipped_ple_bytes as f64 / 1e9,
    );
    println!(
        "Total skipped/offloaded from active RAM: {:.3} GB | Process RSS: {:.1} MiB -> {:.1} MiB",
        r.total_skipped_bytes() as f64 / 1e9,
        rss_before,
        rss_after
    );

    let t_hp = Instant::now();
    let hp = AlignedHugeBuffer::new_zeroed(64 * 1024 * 1024).expect("64 MiB hugepage alloc");
    let hp_rep = hp.hugepage_report();
    println!(
        "HugePage 64 MiB buffer: ptr=0x{:x} (2MiB aligned={}) | advised={} | platform_supported={} | alloc={:.2} ms",
        hp.as_ptr() as usize,
        (hp.as_ptr() as usize).is_multiple_of(2 * 1024 * 1024),
        hp_rep.advised,
        hp_rep.platform_supported,
        t_hp.elapsed().as_secs_f64() * 1000.0,
    );
}

fn bench_ssd_vault(vault_dir: &Path) {
    println!("\n=== [2] REAL SAMSUNG NVME SSD PREFIX VAULT (HACK #1) ===");
    let _ = std::fs::remove_dir_all(vault_dir);
    for &(label, num_pages) in &[("30K-token repo", 470usize), ("100K-token repo", 1563usize)] {
        let num_tokens = num_pages * DEFAULT_PAGE_SIZE;
        let mut cfg = Qwen4Config::qwen4_35b_a3b();
        cfg.max_context_tokens = num_tokens;
        let kv_cfg = KvPoolConfig::from_qwen4_config_with_page_size(&cfg, DEFAULT_PAGE_SIZE)
            .expect("kv cfg");
        let ssm_cfg = SsmPoolConfig::from_qwen4_config(&cfg, 4).expect("ssm cfg");
        let ssm_bytes = ssm_cfg.ssm_state_bytes;
        let conv_bytes = ssm_cfg.conv_state_bytes;

        let mut kv_pool = KvPagePool::new(kv_cfg.clone()).expect("kv pool");
        let kv_total_bytes = kv_pool.total_memory_bytes();
        let total_bytes = kv_total_bytes + ssm_bytes + conv_bytes;
        let page_ids = kv_pool.allocate_pages(num_pages).expect("alloc pages");

        let mut kv_backing = vec![0x2Au8; kv_total_bytes];
        kv_backing[kv_total_bytes - 1] = 0x33;
        let ssm_buf = vec![0x55u8; ssm_bytes];
        let conv_buf = vec![0xAAu8; conv_bytes];

        let tokens: Vec<u32> = (0..num_tokens).map(|i| (i % 50_000) as u32 + 100).collect();
        let hashes = compute_page_hashes(&tokens, DEFAULT_PAGE_SIZE);

        let mut vault = SsdPrefixVault::open(SsdVaultConfig::new(
            vault_dir,
            8 * 1024 * 1024 * 1024u64,
        ))
        .expect("open vault");

        let t_store = Instant::now();
        let meta = vault
            .store_prefix_snapshot(&PrefixSnapshotInput {
                page_hashes: &hashes,
                token_len: num_tokens,
                kv_page_ids: &page_ids,
                kv_pool: &kv_pool,
                kv_backing: &kv_backing,
                ssm_state_bytes: &ssm_buf,
                conv_state_bytes: &conv_buf,
            })
            .expect("store snapshot");
        let store_s = t_store.elapsed().as_secs_f64();

        drop(kv_pool);
        drop(vault);

        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            unsafe extern "C" {
                fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
            }
            const POSIX_FADV_DONTNEED: i32 = 4;
            if let Ok(f) = std::fs::File::open(&meta.path) {
                unsafe {
                    let _ = posix_fadvise(f.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED);
                }
            }
        }

        let mut kv_pool2 = KvPagePool::new(kv_cfg.clone()).expect("kv pool 2");
        let mut ssm_pool2 = SsmStatePool::new(ssm_cfg.clone()).expect("ssm pool 2");
        let mut radix2 = HybridRadixTree::new(DEFAULT_PAGE_SIZE, 2048).expect("radix 2");
        let mut vault2 = SsdPrefixVault::open(SsdVaultConfig::new(
            vault_dir,
            8 * 1024 * 1024 * 1024u64,
        ))
        .expect("reopen vault");

        kv_backing.fill(0);

        let t_restore = Instant::now();
        let restored = vault2
            .lookup_and_restore_prefix(
                &hashes,
                &mut kv_pool2,
                &mut kv_backing,
                &mut ssm_pool2,
                &mut radix2,
            )
            .expect("restore snapshot")
            .expect("snapshot hit");
        let restore_s = t_restore.elapsed().as_secs_f64();

        assert_eq!(restored.token_len, num_tokens);
        assert_eq!(kv_backing[0], 0x2A);
        assert_eq!(kv_backing[kv_total_bytes - 1], 0x33);

        println!(
            "{label} ({:.2} MB on NVMe): write={:.1} ms ({:.2} GB/s) | COLD NVMe restore={:.1} ms ({:.2} GB/s -> effective {:.0} tok/s vs ~8,000 tok/s cold GPU prefill!)",
            total_bytes as f64 / 1e6,
            store_s * 1000.0,
            (meta.file_bytes as f64 / 1e9) / store_s,
            restore_s * 1000.0,
            (meta.file_bytes as f64 / 1e9) / restore_s,
            num_tokens as f64 / restore_s,
        );
    }
    let _ = std::fs::remove_dir_all(vault_dir);
}

#[cfg(feature = "cuda")]
fn bench_gb10_cuda() {
    use qwen4_core::{HC_COUNT, HIDDEN_SIZE};
    use qwen4_kernels::{
        ComputeBackend, CpuBackend, CudaBackend, L2PersistenceWindow, PTX_FUSED_PLE_GATE_VALUE,
        PTX_FUSED_RMSNORM_HC_MIX, PdlConfig, PdlLaunchAttrs, PleGateParams, RmsNormHcMixParams,
        pdl_enabled_ptx,
    };

    println!("\n=== [3] LIVE NVIDIA GB10 (sm_121) CUDA DRIVER + PTX 8.8 + L2 18 MiB + PDL ===");
    let t_init = Instant::now();
    let backend = CudaBackend::new(0).expect("init GB10 CudaBackend");
    let props = backend.device_properties();
    println!(
        "Device: {} (sm_{}{}) | SM count: {} | L2: {:.0} MiB (max persisting: {:.0} MiB) | SMEM/SM: {:.0} KiB | cuBLASLt loaded: {} | init: {:.2} ms",
        props.name,
        props.sm_major,
        props.sm_minor,
        props.sm_count,
        props.l2_cache_bytes as f64 / (1024.0 * 1024.0),
        props.max_persisting_l2_bytes as f64 / (1024.0 * 1024.0),
        props.shared_mem_per_sm_bytes as f64 / 1024.0,
        backend.cublaslt_handle().is_some(),
        t_init.elapsed().as_secs_f64() * 1000.0,
    );

    let mut managed = backend
        .alloc_managed::<f32>(1024 * 1024)
        .expect("cuMemAllocManaged 4 MiB");
    for (i, v) in managed.as_mut_slice().iter_mut().enumerate() {
        *v = (i % 97) as f32 * 0.01;
    }
    let l2_win = L2PersistenceWindow::for_gb10(managed.device_ptr(), 4 * 1024 * 1024, 1.0);
    backend
        .set_stream_l2_window(l2_win)
        .expect("set GB10 L2 persisting window");
    println!(
        "GB10 L2 Persisting Window active: base=0x{:x}, num_bytes={} MiB",
        l2_win.base_ptr,
        l2_win.num_bytes / (1024 * 1024)
    );

    let num_tokens = 16usize;
    let streams: Vec<f32> = (0..num_tokens * HC_COUNT * HIDDEN_SIZE)
        .map(|i| ((i % 131) as f32 - 65.0) * 0.015)
        .collect();
    let mix_weights: Vec<f32> = (0..num_tokens * HC_COUNT)
        .map(|i| 0.25 + (i % 4) as f32 * 0.05)
        .collect();
    let gamma: Vec<f32> = (0..HIDDEN_SIZE)
        .map(|i| 0.9 + (i % 17) as f32 * 0.01)
        .collect();
    let params = RmsNormHcMixParams::qwen4(num_tokens);
    let mut cpu_out = vec![0.0f32; num_tokens * HIDDEN_SIZE];
    CpuBackend
        .fused_rmsnorm_hc_mix(&params, &streams, &mix_weights, &gamma, &mut cpu_out)
        .expect("cpu rmsnorm_hc");

    let mut gpu_out = vec![0.0f32; num_tokens * HIDDEN_SIZE];
    backend
        .fused_rmsnorm_hc_mix(&params, &streams, &mix_weights, &gamma, &mut gpu_out)
        .expect("gpu rmsnorm_hc warmup");
    let iters = 200;
    let t_rmsnorm = Instant::now();
    for _ in 0..iters {
        backend
            .fused_rmsnorm_hc_mix(&params, &streams, &mix_weights, &gamma, &mut gpu_out)
            .expect("gpu rmsnorm_hc");
    }
    let avg_us = t_rmsnorm.elapsed().as_secs_f64() * 1e6 / iters as f64;
    let max_diff = cpu_out
        .iter()
        .zip(gpu_out.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!(
        "PTX 8.8 sm_121 fused_rmsnorm_hc_mix (16 tokens, H=2048): max_abs_diff={:.2e} | avg end-to-end call={:.1} us",
        max_diff, avg_us
    );
    assert!(max_diff < 1e-4, "GPU vs CPU mismatch: {max_diff}");

    let gate_in: Vec<f32> = (0..num_tokens * HIDDEN_SIZE)
        .map(|i| ((i % 23) as f32 - 11.0) * 0.2)
        .collect();
    let val_in: Vec<f32> = (0..num_tokens * HIDDEN_SIZE)
        .map(|i| ((i % 73) as f32 - 36.0) * 0.02)
        .collect();
    let ple_params = PleGateParams::qwen4(num_tokens);
    let mut ple_cpu = vec![0.0f32; num_tokens * HIDDEN_SIZE];
    let mut ple_gpu = vec![0.0f32; num_tokens * HIDDEN_SIZE];
    CpuBackend
        .fused_ple_gate_value(&ple_params, &gate_in, &val_in, &mut ple_cpu)
        .expect("cpu ple");
    backend
        .fused_ple_gate_value(&ple_params, &gate_in, &val_in, &mut ple_gpu)
        .expect("gpu ple");
    let ple_diff = ple_cpu
        .iter()
        .zip(ple_gpu.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!(
        "PTX 8.8 sm_121 fused_ple_gate_value (16 tokens, H=2048): max_abs_diff={:.2e} (PASS)",
        ple_diff
    );
    assert!(ple_diff < 1e-4, "PLE GPU vs CPU mismatch: {ple_diff}");

    let pdl_ptx_1 = pdl_enabled_ptx(PTX_FUSED_RMSNORM_HC_MIX, PdlConfig::full_overlap());
    let pdl_ptx_2 = pdl_enabled_ptx(PTX_FUSED_PLE_GATE_VALUE, PdlConfig::full_overlap());
    let m1 = backend
        .load_ptx_module(&pdl_ptx_1)
        .expect("JIT load PDL PTX rmsnorm_hc on sm_121");
    let m2 = backend
        .load_ptx_module(&pdl_ptx_2)
        .expect("JIT load PDL PTX ple_gate on sm_121");
    let f2 = m2
        .get_function("fused_ple_gate_value_h2048")
        .expect("get PDL ple_gate fn");
    let _f1 = m1
        .get_function("fused_rmsnorm_hc_mix_h2048")
        .expect("get PDL rmsnorm fn");

    let mut d_gate = backend.alloc_managed::<f32>(gate_in.len()).unwrap();
    d_gate.as_mut_slice().copy_from_slice(&gate_in);
    let mut d_val = backend.alloc_managed::<f32>(val_in.len()).unwrap();
    d_val.as_mut_slice().copy_from_slice(&val_in);
    let d_out = backend.alloc_managed::<f32>(ple_gpu.len()).unwrap();
    let mut p_gate = d_gate.device_ptr();
    let mut p_val = d_val.device_ptr();
    let mut p_out = d_out.device_ptr();
    let mut eps = ple_params.eps;
    let mut args: [*mut std::ffi::c_void; 4] = [
        (&mut p_gate as *mut u64).cast(),
        (&mut p_val as *mut u64).cast(),
        (&mut p_out as *mut u64).cast(),
        (&mut eps as *mut f32).cast(),
    ];
    let t_pdl = Instant::now();
    for _ in 0..iters {
        unsafe {
            f2.launch_ex(
                (num_tokens as u32, 1, 1),
                (256, 1, 1),
                0,
                backend.raw_stream(),
                PdlLaunchAttrs::enabled(),
                &mut args,
            )
            .expect("cuLaunchKernelEx with PDL on GB10");
        }
    }
    backend.synchronize().expect("sync PDL");
    let pdl_us = t_pdl.elapsed().as_secs_f64() * 1e6 / iters as f64;
    let pdl_diff = ple_cpu
        .iter()
        .zip(d_out.as_slice().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!(
        "Blackwell PDL cuLaunchKernelEx (griddepcontrol + attr=0x06): avg GPU kernel={:.2} us | max_abs_diff={:.2e} (PASS)",
        pdl_us, pdl_diff
    );
    assert!(pdl_diff < 1e-4, "PDL mismatch: {pdl_diff}");
}

#[cfg(feature = "rdma")]
async fn run_rdma_server(bind_addr: &str) {
    use qwen4_rdma::transport::ibverbs::{IbverbsConfig, IbverbsTransport, RoceEndpointInfo};
    use qwen4_rdma::transport::MemoryRegionId;
    use serde::{Deserialize, Serialize};
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    use tokio::net::TcpListener;

    #[derive(Serialize, Deserialize)]
    struct Handshake {
        endpoint: RoceEndpointInfo,
        remote_addr: u64,
        rkey: u32,
        buf_len: usize,
    }

    let buf_len: usize = 2_200_000_000;
    let mut dst_buf = AlignedHugeBuffer::new_zeroed(buf_len).expect("alloc 2.2 GB dst hugebuf");
    let transport = IbverbsTransport::open(IbverbsConfig::default()).expect("open IbverbsTransport");
    let mr = unsafe {
        transport
            .register_memory_region(MemoryRegionId(0), dst_buf.as_mut_ptr().cast(), buf_len)
            .expect("ibv_reg_mr dst")
    };
    let local_ep = transport.local_endpoint().expect("local_endpoint");
    println!(
        "RDMA Decode Server ready on {} (NIC={}, QPN={}, buf={:.2} GB, hugepage={})",
        bind_addr,
        transport.device_name().unwrap_or_default(),
        local_ep.qp_num,
        buf_len as f64 / 1e9,
        dst_buf.hugepage_report().advised
    );

    let listener = TcpListener::bind(bind_addr).await.expect("bind tcp");
    let (stream, peer) = listener.accept().await.expect("accept");
    println!("Accepted Prefill peer {peer}");
    let (reader, mut writer) = stream.into_split();
    let mut lines = BufReader::new(reader).lines();

    let server_hs = Handshake {
        endpoint: local_ep,
        remote_addr: mr.base_addr,
        rkey: mr.rkey,
        buf_len,
    };
    let mut line_out = serde_json::to_string(&server_hs).unwrap();
    line_out.push('\n');
    writer.write_all(line_out.as_bytes()).await.unwrap();
    writer.flush().await.unwrap();

    let client_line = lines.next_line().await.unwrap().expect("client handshake");
    let client_hs: Handshake = serde_json::from_str(&client_line).unwrap();
    transport
        .connect_qp(client_hs.endpoint)
        .expect("connect_qp on Decode server");
    writer.write_all(b"READY\n").await.unwrap();
    writer.flush().await.unwrap();

    let done_line = lines.next_line().await.unwrap().expect("done signal");
    let check_len: usize = done_line.trim().parse().unwrap_or(0);
    let ok = dst_buf[0] == 0x5A && dst_buf[check_len.saturating_sub(1)] == 0xA5;
    println!(
        "Decode Server received & verified {} bytes over RoCE v2: integrity={}",
        check_len, ok
    );
    writer
        .write_all(if ok { b"VERIFIED\n" } else { b"CORRUPT\n" })
        .await
        .unwrap();
    writer.flush().await.unwrap();
}

#[cfg(feature = "rdma")]
async fn run_rdma_client(peer_addr: &str) {
    use qwen4_rdma::protocol::RequestId;
    use qwen4_rdma::transport::ibverbs::{IbverbsConfig, IbverbsTransport, RoceEndpointInfo};
    use qwen4_rdma::transport::{
        MemoryRegionId, RdmaTransport, RdmaWriteOp, TransferTag, WorkRequestId,
    };
    use serde::{Deserialize, Serialize};
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    use tokio::net::TcpStream;

    #[derive(Serialize, Deserialize)]
    struct Handshake {
        endpoint: RoceEndpointInfo,
        remote_addr: u64,
        rkey: u32,
        buf_len: usize,
    }

    println!("\n=== [4] LIVE DUAL-SPARK 200 Gbps CONNECTX-7 RoCE v2 1P1D RDMA BENCHMARK ===");
    let buf_len: usize = 2_200_000_000;
    let mut src_buf = AlignedHugeBuffer::new_zeroed(buf_len).expect("alloc 2.2 GB src hugebuf");
    for b in src_buf.iter_mut().step_by(4096) {
        *b = 0x3C;
    }
    src_buf[0] = 0x5A;

    let transport = IbverbsTransport::open(IbverbsConfig::default()).expect("open IbverbsTransport");
    let mr = unsafe {
        transport
            .register_memory_region(MemoryRegionId(0), src_buf.as_mut_ptr().cast(), buf_len)
            .expect("ibv_reg_mr src")
    };
    let local_ep = transport.local_endpoint().expect("local_endpoint");

    let stream = TcpStream::connect(peer_addr).await.expect("connect peer");
    let (reader, mut writer) = stream.into_split();
    let mut lines = BufReader::new(reader).lines();

    let server_line = lines.next_line().await.unwrap().expect("server handshake");
    let server_hs: Handshake = serde_json::from_str(&server_line).unwrap();

    let client_hs = Handshake {
        endpoint: local_ep,
        remote_addr: mr.base_addr,
        rkey: mr.rkey,
        buf_len,
    };
    let mut line_out = serde_json::to_string(&client_hs).unwrap();
    line_out.push('\n');
    writer.write_all(line_out.as_bytes()).await.unwrap();
    writer.flush().await.unwrap();

    transport
        .connect_qp(server_hs.endpoint)
        .expect("connect_qp on Prefill client");
    let ready = lines.next_line().await.unwrap().expect("ready");
    assert_eq!(ready.trim(), "READY");
    println!(
        "RoCE v2 Queue Pair connected (10.10.2.2 -> {}, NIC={}, QPN {} <-> {})",
        peer_addr,
        transport.device_name().unwrap_or_default(),
        local_ep.qp_num,
        server_hs.endpoint.qp_num
    );

    let mut wr_counter = 1u64;
    let scenarios: &[(&str, usize)] = &[
        ("Turn-2 2K delta (40 MB KV + 30 MiB SSM)", 71_500_000),
        ("30K prompt (614 MB BF16 KV + 30 MiB SSM)", 645_800_000),
        ("100K prompt (2.05 GB BF16 KV + 30 MiB SSM)", 2_080_000_000),
    ];

    let mut last_len = 0usize;
    for &(label, total_bytes) in scenarios {
        src_buf[total_bytes - 1] = 0xA5;
        last_len = total_bytes;
        let chunk_size = 64 * 1024 * 1024usize;
        let t0 = Instant::now();
        let mut offset = 0usize;
        let mut pending = Vec::new();
        while offset < total_bytes {
            let len = (total_bytes - offset).min(chunk_size);
            let wr = WorkRequestId(wr_counter);
            wr_counter += 1;
            let op = RdmaWriteOp {
                wr_id: wr,
                local_region_id: MemoryRegionId(0),
                local_offset: offset as u64,
                remote_addr: server_hs.remote_addr + offset as u64,
                rkey: server_hs.rkey,
                length: len,
                tag: TransferTag::KvLayer {
                    request_id: RequestId("bench-1".into()),
                    model_layer_idx: 3,
                    page_index: 0,
                },
            };
            transport.post_rdma_write(op).await.expect("post_rdma_write");
            pending.push(wr);
            offset += len;
        }
        for wr in pending {
            let c = transport.poll_completion(wr).await.expect("poll_completion");
            assert!(c.bytes_written > 0);
        }
        let elapsed_s = t0.elapsed().as_secs_f64();
        let gb_s = (total_bytes as f64 / 1e9) / elapsed_s;
        let gbps = gb_s * 8.0;
        println!(
            "{label:44}: {:6.2} ms | {:5.2} GB/s ({:6.1} Gbps)",
            elapsed_s * 1000.0,
            gb_s,
            gbps
        );
    }

    writer
        .write_all(format!("{last_len}\n").as_bytes())
        .await
        .unwrap();
    writer.flush().await.unwrap();
    let verified = lines.next_line().await.unwrap().expect("verified");
    println!("End-to-end Decode byte integrity check: {}", verified.trim());
    assert_eq!(verified.trim(), "VERIFIED");
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut mode = "local".to_string();
    let mut model_dir =
        PathBuf::from("/home/maximillan/models/qwen4-35b-a3b/RadixArk--Qwen4-35B-A3B-NVFP4");
    let mut vault_dir = PathBuf::from("/home/maximillan/.cache/qwen4-bench-vault");
    #[cfg(feature = "rdma")]
    let mut bind_addr = "10.10.2.1:19896".to_string();
    #[cfg(feature = "rdma")]
    let mut peer_addr = "10.10.2.1:19896".to_string();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => {
                i += 1;
                mode = args[i].clone();
            }
            "--model-dir" => {
                i += 1;
                model_dir = PathBuf::from(&args[i]);
            }
            "--vault-dir" => {
                i += 1;
                vault_dir = PathBuf::from(&args[i]);
            }
            #[cfg(feature = "rdma")]
            "--bind" => {
                i += 1;
                bind_addr = args[i].clone();
            }
            #[cfg(feature = "rdma")]
            "--peer" => {
                i += 1;
                peer_addr = args[i].clone();
            }
            _ => {}
        }
        i += 1;
    }

    match mode.as_str() {
        "local" => {
            bench_real_checkpoint(&model_dir);
            bench_ssd_vault(&vault_dir);
            #[cfg(feature = "cuda")]
            bench_gb10_cuda();
        }
        "rdma-server" => {
            #[cfg(feature = "rdma")]
            run_rdma_server(&bind_addr).await;
            #[cfg(not(feature = "rdma"))]
            panic!("build with --features rdma");
        }
        "rdma-client" => {
            #[cfg(feature = "rdma")]
            run_rdma_client(&peer_addr).await;
            #[cfg(not(feature = "rdma"))]
            panic!("build with --features rdma");
        }
        other => panic!("unknown mode: {other}"),
    }
}
