//! Dual-Spark ConnectX-7 RoCE v2 RDMA weight broadcast tool.
//!
//! Streams a full 21.5 GB (40-layer Qwen4 `fp8-dense`) weight image directly from one DGX Spark's
//! 2 MiB-aligned hugepage buffer into the peer Spark's 2 MiB-aligned hugepage ATS buffer using
//! one-sided pipelined `IBV_WR_RDMA_WRITE` across one or more Queue Pairs and ConnectX-7 ports
//! (`roceP2p1s0f1`, `rocep1s0f1`), with zero SSD I/O on the receiver and full-payload FNV-1a
//! 64-bit integrity verification.

#[cfg(feature = "rdma")]
mod app {
    use std::collections::VecDeque;
    use std::ffi::c_void;
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::time::Instant;

    use anyhow::{Context, Result, bail};
    use qwen4_rdma::protocol::RequestId;
    use qwen4_rdma::transport::ibverbs::{IbverbsConfig, IbverbsTransport, RoceEndpointInfo};
    use qwen4_rdma::transport::{
        MemoryRegionId, RdmaTransport, RdmaWriteOp, TransferTag, WorkRequestId,
    };
    use qwen4_weights::{FLAT_DATA_ALIGN, FlatWeightImage, MmapHugeAnon};
    use serde::{Deserialize, Serialize};
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    use tokio::net::{TcpListener, TcpStream};

    const DEFAULT_TOTAL_BYTES: usize = 21_500_000_000;
    const DEFAULT_CHUNK_MIB: usize = 64;
    const DEFAULT_MR_CHUNK_MIB: usize = 1024;
    const DEFAULT_INFLIGHT: usize = 16;
    const HASH_BLOCK_BYTES: usize = 16 * 1024 * 1024;
    const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Role {
        Receiver,
        Sender,
    }

    #[derive(Debug, Clone)]
    struct CliArgs {
        role: Role,
        bind: String,
        peer: String,
        ib_devs: Vec<String>,
        gid_index: u8,
        bytes: Option<usize>,
        image: Option<PathBuf>,
        qp_count: Option<usize>,
        chunk_mib: usize,
        mr_chunk_mib: usize,
        inflight: usize,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct BufferSlice {
        pub qp_index: usize,
        pub offset: usize,
        pub len: usize,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct SubRegionPlan {
        pub region_id: u32,
        pub offset_in_slice: usize,
        pub len: usize,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    struct BroadcastInit {
        total_bytes: usize,
        qp_count: usize,
        mr_chunk_bytes: usize,
        source_label: String,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    struct RemoteSubRegion {
        region_id: u32,
        offset_in_slice: usize,
        remote_addr: u64,
        rkey: u32,
        length: usize,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    struct ReceiverQpMeta {
        qp_index: usize,
        device_name: String,
        endpoint: RoceEndpointInfo,
        slice_offset: usize,
        slice_len: usize,
        subregions: Vec<RemoteSubRegion>,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    struct ReceiverReady {
        qps: Vec<ReceiverQpMeta>,
        alloc_and_reg_ms: f64,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    struct SenderQpMeta {
        qp_index: usize,
        device_name: String,
        endpoint: RoceEndpointInfo,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    struct SenderReady {
        qps: Vec<SenderQpMeta>,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    struct BroadcastDone {
        total_bytes: usize,
        expected_fnv1a64: u64,
        sender_elapsed_ms: f64,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    struct VerifyReply {
        verified: bool,
        actual_fnv1a64: u64,
        verify_ms: f64,
        receiver_elapsed_ms: f64,
    }

    struct LocalQpBundle {
        qp_index: usize,
        device_name: String,
        transport: Arc<IbverbsTransport>,
        endpoint: RoceEndpointInfo,
        slice: BufferSlice,
        subregions: Vec<RemoteSubRegion>,
    }

    struct QpTransferStats {
        qp_index: usize,
        device_name: String,
        bytes_sent: usize,
        wr_count: usize,
        elapsed_ms: f64,
    }

    enum SenderPayload {
        HugeAnon { buf: MmapHugeAnon, len: usize },
        FlatImage(FlatWeightImage),
    }

    impl SenderPayload {
        fn as_slice(&self) -> &[u8] {
            match self {
                Self::HugeAnon { buf, len } => &buf.as_slice()[..*len],
                Self::FlatImage(img) => img.data_slice(),
            }
        }

        fn base_ptr_usize(&self) -> usize {
            match self {
                Self::HugeAnon { buf, .. } => buf.as_ptr() as usize,
                Self::FlatImage(img) => img.data_ptr() as usize,
            }
        }

        fn len(&self) -> usize {
            match self {
                Self::HugeAnon { len, .. } => *len,
                Self::FlatImage(img) => img.data_len(),
            }
        }
    }

    fn print_usage() {
        eprintln!(
            "Usage: rdma_weight_broadcast --role <receiver|sender> [options]\n\
             Options:\n\
               --role <receiver|sender>      Required role\n\
               --bind <host:port>            Receiver TCP bind address (default 0.0.0.0:19100)\n\
               --peer <host:port>            Sender TCP peer address (default 198.51.100.1:19100)\n\
               --ib-dev <dev>                Single RDMA device (default roceP2p1s0f1)\n\
               --ib-devs <d1,d2,...>         Comma-separated RDMA devices for dual-NIC striping\n\
               --gid-index <u8>              RoCE v2 GID index (default 3)\n\
               --bytes <usize>               Payload bytes (sender default 21500000000; receiver auto-sizes if omitted)\n\
               --image <path.q4bin>          Sender .q4bin flat weight image to broadcast\n\
               --qp-count <usize>            Total parallel Queue Pairs across ib-devs (default ib_devs.len())\n\
               --chunk-mib <usize>           Per-WR RDMA_WRITE size in MiB (default 64, max 1024)\n\
               --mr-chunk-mib <usize>        Per-ibv_reg_mr sub-region size in MiB (default 1024)\n\
               --inflight <usize>            Max pipelined WRs in flight per QP (default 16, max 256)"
        );
    }

    fn parse_args() -> Result<CliArgs> {
        let args: Vec<String> = std::env::args().collect();
        let mut role: Option<Role> = None;
        let mut bind = "0.0.0.0:19100".to_string();
        let mut peer = "198.51.100.1:19100".to_string();
        let mut ib_devs: Vec<String> = Vec::new();
        let mut gid_index: u8 = 3;
        let mut bytes: Option<usize> = None;
        let mut image: Option<PathBuf> = None;
        let mut qp_count: Option<usize> = None;
        let mut chunk_mib: usize = DEFAULT_CHUNK_MIB;
        let mut mr_chunk_mib: usize = DEFAULT_MR_CHUNK_MIB;
        let mut inflight: usize = DEFAULT_INFLIGHT;

        let mut i = 1usize;
        while i < args.len() {
            let flag = args[i].as_str();
            let next = |idx: &mut usize, name: &str| -> Result<String> {
                *idx += 1;
                args.get(*idx)
                    .cloned()
                    .with_context(|| format!("missing value for {name}"))
            };
            match flag {
                "-h" | "--help" => {
                    print_usage();
                    std::process::exit(0);
                }
                "--role" => {
                    let val = next(&mut i, "--role")?;
                    role = Some(match val.as_str() {
                        "receiver" => Role::Receiver,
                        "sender" => Role::Sender,
                        other => bail!("invalid --role `{other}` (expected receiver or sender)"),
                    });
                }
                "--bind" => bind = next(&mut i, "--bind")?,
                "--peer" => peer = next(&mut i, "--peer")?,
                "--ib-dev" => {
                    ib_devs = vec![next(&mut i, "--ib-dev")?];
                }
                "--ib-devs" => {
                    let raw = next(&mut i, "--ib-devs")?;
                    ib_devs = raw
                        .split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(ToOwned::to_owned)
                        .collect();
                }
                "--gid-index" => {
                    gid_index = next(&mut i, "--gid-index")?
                        .parse()
                        .context("invalid --gid-index")?;
                }
                "--bytes" => {
                    bytes = Some(
                        next(&mut i, "--bytes")?
                            .parse()
                            .context("invalid --bytes")?,
                    );
                }
                "--image" => {
                    image = Some(PathBuf::from(next(&mut i, "--image")?));
                }
                "--qp-count" => {
                    qp_count = Some(
                        next(&mut i, "--qp-count")?
                            .parse()
                            .context("invalid --qp-count")?,
                    );
                }
                "--chunk-mib" => {
                    chunk_mib = next(&mut i, "--chunk-mib")?
                        .parse()
                        .context("invalid --chunk-mib")?;
                }
                "--mr-chunk-mib" => {
                    mr_chunk_mib = next(&mut i, "--mr-chunk-mib")?
                        .parse()
                        .context("invalid --mr-chunk-mib")?;
                }
                "--inflight" => {
                    inflight = next(&mut i, "--inflight")?
                        .parse()
                        .context("invalid --inflight")?;
                }
                other => bail!("unknown argument `{other}`"),
            }
            i += 1;
        }

        let role = role.context("--role <receiver|sender> is required")?;
        if ib_devs.is_empty() {
            ib_devs.push("roceP2p1s0f1".to_string());
        }
        if chunk_mib == 0 || chunk_mib > 1024 {
            bail!("--chunk-mib must be in 1..=1024 (ConnectX-7 max single WR length is 1 GiB)");
        }
        if mr_chunk_mib == 0 || mr_chunk_mib > 4096 {
            bail!("--mr-chunk-mib must be in 1..=4096");
        }
        if inflight == 0 || inflight > 256 {
            bail!("--inflight must be in 1..=256");
        }
        if let Some(q) = qp_count
            && q == 0
        {
            bail!("--qp-count must be >= 1");
        }

        Ok(CliArgs {
            role,
            bind,
            peer,
            ib_devs,
            gid_index,
            bytes,
            image,
            qp_count,
            chunk_mib,
            mr_chunk_mib,
            inflight,
        })
    }

    pub fn partition_slices(total_bytes: usize, qp_count: usize) -> Vec<BufferSlice> {
        let q = qp_count.max(1);
        if total_bytes == 0 {
            return (0..q)
                .map(|qp_index| BufferSlice {
                    qp_index,
                    offset: 0,
                    len: 0,
                })
                .collect();
        }
        let align = if total_bytes >= q.saturating_mul(FLAT_DATA_ALIGN) {
            FLAT_DATA_ALIGN
        } else if total_bytes >= q.saturating_mul(4096) {
            4096
        } else {
            1
        };
        let raw_per_qp = total_bytes.div_ceil(q);
        let stride = raw_per_qp.div_ceil(align).saturating_mul(align).max(1);
        let mut slices = Vec::with_capacity(q);
        for qp_index in 0..q {
            let offset = (qp_index.saturating_mul(stride)).min(total_bytes);
            let end = if qp_index + 1 == q {
                total_bytes
            } else {
                offset.saturating_add(stride).min(total_bytes)
            };
            slices.push(BufferSlice {
                qp_index,
                offset,
                len: end.saturating_sub(offset),
            });
        }
        slices
    }

    pub fn build_subregions(slice_len: usize, mr_chunk_bytes: usize) -> Vec<SubRegionPlan> {
        if slice_len == 0 {
            return Vec::new();
        }
        let step = mr_chunk_bytes.max(1);
        let mut out = Vec::with_capacity(slice_len.div_ceil(step));
        let mut offset = 0usize;
        let mut region_id = 0u32;
        while offset < slice_len {
            let len = (slice_len - offset).min(step);
            out.push(SubRegionPlan {
                region_id,
                offset_in_slice: offset,
                len,
            });
            offset += len;
            region_id += 1;
        }
        out
    }

    fn worker_thread_count() -> usize {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8)
            .clamp(1, 24)
    }

    /// Deterministic high-bandwidth parallel pattern generator for synthetic 21.5 GB weight images.
    fn fill_deterministic_pattern_parallel(buf: &mut [u8]) {
        let threads = worker_thread_count();
        let total_blocks = buf.len().div_ceil(HASH_BLOCK_BYTES);
        let blocks_per_thread = total_blocks.div_ceil(threads).max(1);
        let base_addr = buf.as_mut_ptr() as usize;
        let total_len = buf.len();

        std::thread::scope(|scope| {
            for t in 0..threads {
                let first_block = t * blocks_per_thread;
                if first_block >= total_blocks {
                    break;
                }
                let last_block = (first_block + blocks_per_thread).min(total_blocks);
                scope.spawn(move || {
                    for b in first_block..last_block {
                        let start = b * HASH_BLOCK_BYTES;
                        let end = (start + HASH_BLOCK_BYTES).min(total_len);
                        // SAFETY: `[start, end)` intervals are strictly disjoint across threads.
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                (base_addr + start) as *mut u8,
                                end - start,
                            )
                        };
                        let mut state = 0x9E37_79B9_7F4A_7C15u64
                            ^ ((b as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                        let mut chunks = dst.chunks_exact_mut(8);
                        for word in &mut chunks {
                            state = state
                                .wrapping_mul(6_364_136_223_846_793_005)
                                .wrapping_add(1_442_695_040_888_963_407);
                            word.copy_from_slice(&state.to_le_bytes());
                        }
                        let rem = chunks.into_remainder();
                        if !rem.is_empty() {
                            state = state
                                .wrapping_mul(6_364_136_223_846_793_005)
                                .wrapping_add(1_442_695_040_888_963_407);
                            let tail = state.to_le_bytes();
                            rem.copy_from_slice(&tail[..rem.len()]);
                        }
                    }
                });
            }
        });
    }

    /// Pre-faults 2 MiB transparent hugepages in parallel so `ibv_reg_mr` does not stall on
    /// single-threaded demand paging.
    fn prefault_hugepages_parallel(buf: &mut [u8]) {
        let threads = worker_thread_count();
        let stride = (buf.len().div_ceil(threads))
            .div_ceil(FLAT_DATA_ALIGN)
            .saturating_mul(FLAT_DATA_ALIGN)
            .max(FLAT_DATA_ALIGN);
        let base_addr = buf.as_mut_ptr() as usize;
        let total_len = buf.len();

        std::thread::scope(|scope| {
            for t in 0..threads {
                let start = t * stride;
                if start >= total_len {
                    break;
                }
                let end = (start + stride).min(total_len);
                scope.spawn(move || {
                    // SAFETY: Disjoint byte ranges inside `buf`.
                    let slice = unsafe {
                        std::slice::from_raw_parts_mut((base_addr + start) as *mut u8, end - start)
                    };
                    let mut pos = 0usize;
                    while pos < slice.len() {
                        slice[pos] = 0;
                        pos += 4096;
                    }
                });
            }
        });
    }

    fn fnv1a64_block(bytes: &[u8]) -> u64 {
        let mut h = FNV_OFFSET_BASIS;
        let mut chunks = bytes.chunks_exact(8);
        for word in &mut chunks {
            let v = u64::from_le_bytes([
                word[0], word[1], word[2], word[3], word[4], word[5], word[6], word[7],
            ]);
            h ^= v;
            h = h.wrapping_mul(FNV_PRIME);
        }
        for &b in chunks.remainder() {
            h ^= u64::from(b);
            h = h.wrapping_mul(FNV_PRIME);
        }
        h
    }

    /// Computes a deterministic 100%-byte-coverage FNV-1a 64-bit checksum over the entire payload
    /// by hashing fixed 16 MiB blocks in parallel and folding block digests with FNV-1a 64-bit.
    pub fn fnv1a64_full_parallel(data: &[u8]) -> u64 {
        if data.is_empty() {
            return FNV_OFFSET_BASIS;
        }
        let num_blocks = data.len().div_ceil(HASH_BLOCK_BYTES);
        let threads = worker_thread_count().min(num_blocks);
        let blocks_per_thread = num_blocks.div_ceil(threads);
        let mut block_hashes = vec![0u64; num_blocks];

        std::thread::scope(|scope| {
            for (t, out_chunk) in block_hashes.chunks_mut(blocks_per_thread).enumerate() {
                let first_block = t * blocks_per_thread;
                scope.spawn(move || {
                    for (local_i, slot) in out_chunk.iter_mut().enumerate() {
                        let b = first_block + local_i;
                        let start = b * HASH_BLOCK_BYTES;
                        let end = (start + HASH_BLOCK_BYTES).min(data.len());
                        *slot = fnv1a64_block(&data[start..end]);
                    }
                });
            }
        });

        let mut final_hash = FNV_OFFSET_BASIS;
        final_hash ^= data.len() as u64;
        final_hash = final_hash.wrapping_mul(FNV_PRIME);
        for bh in block_hashes {
            final_hash ^= bh;
            final_hash = final_hash.wrapping_mul(FNV_PRIME);
        }
        final_hash
    }

    fn open_and_register_qps(
        base_ptr_usize: usize,
        total_bytes: usize,
        ib_devs: &[String],
        gid_index: u8,
        qp_count: usize,
        mr_chunk_bytes: usize,
    ) -> Result<Vec<LocalQpBundle>> {
        let slices = partition_slices(total_bytes, qp_count);
        let mut results: Vec<Option<Result<LocalQpBundle>>> =
            (0..slices.len()).map(|_| None).collect();

        std::thread::scope(|scope| {
            for (slice, slot) in slices.into_iter().zip(results.iter_mut()) {
                let dev_name = ib_devs[slice.qp_index % ib_devs.len()].clone();
                scope.spawn(move || {
                    let res = (|| -> Result<LocalQpBundle> {
                        let cfg = IbverbsConfig {
                            preferred_devices: vec![dev_name.clone()],
                            gid_index,
                            cq_depth: 1024,
                            max_send_wr: 512,
                            ..IbverbsConfig::default()
                        };
                        let transport = Arc::new(
                            IbverbsTransport::open(cfg)
                                .with_context(|| format!("open IbverbsTransport on {dev_name}"))?,
                        );
                        let actual_dev = transport.device_name().context("query device_name")?;
                        let endpoint = transport.local_endpoint().context("query local_endpoint")?;
                        let plans = build_subregions(slice.len, mr_chunk_bytes);
                        let mut subregions = Vec::with_capacity(plans.len());

                        for plan in plans {
                            let addr =
                                (base_ptr_usize + slice.offset + plan.offset_in_slice) as *mut c_void;
                            // SAFETY: `base_ptr_usize` points to a valid `MmapHugeAnon` /
                            // `FlatWeightImage` buffer of length `>= total_bytes` that outlives
                            // all `IbverbsTransport` handles created for this broadcast.
                            let reg = unsafe {
                                transport
                                    .register_memory_region(
                                        MemoryRegionId(plan.region_id),
                                        addr,
                                        plan.len,
                                    )
                                    .with_context(|| {
                                        format!(
                                            "ibv_reg_mr qp={} dev={} region={} len={}",
                                            slice.qp_index, actual_dev, plan.region_id, plan.len
                                        )
                                    })?
                            };
                            subregions.push(RemoteSubRegion {
                                region_id: plan.region_id,
                                offset_in_slice: plan.offset_in_slice,
                                remote_addr: reg.base_addr,
                                rkey: reg.rkey,
                                length: reg.length,
                            });
                        }

                        Ok(LocalQpBundle {
                            qp_index: slice.qp_index,
                            device_name: actual_dev,
                            transport,
                            endpoint,
                            slice,
                            subregions,
                        })
                    })();
                    *slot = Some(res);
                });
            }
        });

        let mut bundles = Vec::with_capacity(results.len());
        for slot in results {
            bundles.push(slot.expect("worker thread wrote result")?);
        }
        bundles.sort_by_key(|b| b.qp_index);
        Ok(bundles)
    }

    async fn send_json_line<T: Serialize>(
        writer: &mut tokio::net::tcp::OwnedWriteHalf,
        msg: &T,
    ) -> Result<()> {
        let mut line = serde_json::to_string(msg)?;
        line.push('\n');
        writer.write_all(line.as_bytes()).await?;
        writer.flush().await?;
        Ok(())
    }

    async fn recv_json_line<T: for<'de> Deserialize<'de>>(
        lines: &mut tokio::io::Lines<BufReader<tokio::net::tcp::OwnedReadHalf>>,
        label: &str,
    ) -> Result<T> {
        let line = lines
            .next_line()
            .await?
            .with_context(|| format!("unexpected EOF waiting for {label}"))?;
        serde_json::from_str(&line).with_context(|| format!("parse {label} JSON"))
    }

    async fn run_receiver(args: CliArgs) -> Result<()> {
        let listener = TcpListener::bind(&args.bind)
            .await
            .with_context(|| format!("bind receiver TCP on {}", args.bind))?;
        println!(
            "RDMA Weight Broadcast RECEIVER listening on {} (devs={:?}, gid_index={})",
            args.bind, args.ib_devs, args.gid_index
        );

        let (stream, peer_addr) = listener.accept().await.context("accept sender TCP")?;
        println!("Accepted sender connection from {peer_addr}");
        let (reader, mut writer) = stream.into_split();
        let mut lines = BufReader::new(reader).lines();

        let init: BroadcastInit = recv_json_line(&mut lines, "BroadcastInit").await?;
        let alloc_bytes = args.bytes.unwrap_or(init.total_bytes).max(init.total_bytes);
        let qp_count = args.qp_count.unwrap_or(init.qp_count);
        if qp_count != init.qp_count {
            bail!(
                "QP count mismatch: receiver --qp-count={qp_count}, sender qp_count={}",
                init.qp_count
            );
        }
        println!(
            "Preparing 2 MiB-aligned hugepage ATS buffer: payload={} bytes ({:.3} GB), alloc={} bytes, qps={}, source={}",
            init.total_bytes,
            init.total_bytes as f64 / 1e9,
            alloc_bytes,
            qp_count,
            init.source_label
        );

        let t_prep = Instant::now();
        let mut dst_buf = MmapHugeAnon::new(alloc_bytes).context("allocate MmapHugeAnon")?;
        let aligned = (dst_buf.as_ptr() as usize).is_multiple_of(FLAT_DATA_ALIGN);
        prefault_hugepages_parallel(&mut dst_buf.as_mut_slice()[..init.total_bytes]);

        let base_ptr_usize = dst_buf.as_mut_ptr() as usize;
        let ib_devs = args.ib_devs.clone();
        let gid_index = args.gid_index;
        let total_bytes = init.total_bytes;
        let mr_chunk_bytes = init.mr_chunk_bytes;
        let qps = tokio::task::spawn_blocking(move || {
            open_and_register_qps(
                base_ptr_usize,
                total_bytes,
                &ib_devs,
                gid_index,
                qp_count,
                mr_chunk_bytes,
            )
        })
        .await
        .context("join receiver QP setup")??;
        let alloc_and_reg_ms = t_prep.elapsed().as_secs_f64() * 1000.0;

        println!(
            "Receiver buffer ready: ptr=0x{:x} (2MiB-aligned={}), registered {} QPs in {:.1} ms",
            dst_buf.as_ptr() as usize,
            aligned,
            qps.len(),
            alloc_and_reg_ms
        );

        let ready_msg = ReceiverReady {
            qps: qps
                .iter()
                .map(|q| ReceiverQpMeta {
                    qp_index: q.qp_index,
                    device_name: q.device_name.clone(),
                    endpoint: q.endpoint,
                    slice_offset: q.slice.offset,
                    slice_len: q.slice.len,
                    subregions: q.subregions.clone(),
                })
                .collect(),
            alloc_and_reg_ms,
        };
        send_json_line(&mut writer, &ready_msg).await?;

        let sender_ready: SenderReady = recv_json_line(&mut lines, "SenderReady").await?;
        if sender_ready.qps.len() != qps.len() {
            bail!(
                "SenderReady QP count {} != receiver QP count {}",
                sender_ready.qps.len(),
                qps.len()
            );
        }
        for (local_qp, remote_qp) in qps.iter().zip(sender_ready.qps.iter()) {
            local_qp
                .transport
                .connect_qp(remote_qp.endpoint)
                .with_context(|| {
                    format!(
                        "connect receiver QP {} ({} <-> {})",
                        local_qp.qp_index, local_qp.device_name, remote_qp.device_name
                    )
                })?;
            println!(
                "  QP {} linked: {} (QPN {}) <-> {} (QPN {}) | slice=[{}..{}) ({:.3} GB, {} MRs)",
                local_qp.qp_index,
                local_qp.device_name,
                local_qp.endpoint.qp_num,
                remote_qp.device_name,
                remote_qp.endpoint.qp_num,
                local_qp.slice.offset,
                local_qp.slice.offset + local_qp.slice.len,
                local_qp.slice.len as f64 / 1e9,
                local_qp.subregions.len(),
            );
        }

        let t_transfer = Instant::now();
        writer.write_all(b"GO\n").await?;
        writer.flush().await?;

        let done: BroadcastDone = recv_json_line(&mut lines, "BroadcastDone").await?;
        let receiver_elapsed_ms = t_transfer.elapsed().as_secs_f64() * 1000.0;

        let t_verify = Instant::now();
        let actual_fnv1a64 = fnv1a64_full_parallel(&dst_buf.as_slice()[..done.total_bytes]);
        let verify_ms = t_verify.elapsed().as_secs_f64() * 1000.0;
        let verified = actual_fnv1a64 == done.expected_fnv1a64;

        let gb_s = (done.total_bytes as f64 / 1e9) / (receiver_elapsed_ms / 1000.0).max(1e-9);
        let gbps = gb_s * 8.0;
        let status = if verified { "VERIFIED" } else { "MISMATCH" };
        println!(
            "RECEIVER RESULT: bytes={} ({:.3} GB) | elapsed_ms={:.2} | {:.2} GB/s ({:.1} Gbps) | verify_ms={:.1} | expected={:#018x} actual={:#018x} | {}",
            done.total_bytes,
            done.total_bytes as f64 / 1e9,
            receiver_elapsed_ms,
            gb_s,
            gbps,
            verify_ms,
            done.expected_fnv1a64,
            actual_fnv1a64,
            status
        );

        let reply = VerifyReply {
            verified,
            actual_fnv1a64,
            verify_ms,
            receiver_elapsed_ms,
        };
        send_json_line(&mut writer, &reply).await?;

        // Drop QPs before dropping `dst_buf` so `ibv_dereg_mr` runs while memory is still mapped.
        drop(qps);
        drop(dst_buf);

        if !verified {
            bail!(
                "payload FNV-1a checksum mismatch: expected {:#018x}, got {:#018x}",
                done.expected_fnv1a64,
                actual_fnv1a64
            );
        }
        Ok(())
    }

    async fn stream_qp_slice(
        transport: Arc<IbverbsTransport>,
        qp_index: usize,
        device_name: String,
        remote_subregions: Vec<RemoteSubRegion>,
        chunk_bytes: usize,
        inflight_limit: usize,
    ) -> Result<QpTransferStats> {
        let t0 = Instant::now();
        let mut inflight: VecDeque<WorkRequestId> = VecDeque::with_capacity(inflight_limit);
        let mut wr_seq = 0usize;
        let mut bytes_sent = 0usize;
        let wr_base = ((qp_index as u64) + 1) << 40;

        for sub in &remote_subregions {
            let mut sub_off = 0usize;
            while sub_off < sub.length {
                let len = (sub.length - sub_off).min(chunk_bytes);
                let wr_id = WorkRequestId(wr_base | (wr_seq as u64));
                let op = RdmaWriteOp {
                    wr_id,
                    local_region_id: MemoryRegionId(sub.region_id),
                    local_offset: sub_off as u64,
                    remote_addr: sub.remote_addr + sub_off as u64,
                    rkey: sub.rkey,
                    length: len,
                    tag: TransferTag::KvLayer {
                        request_id: RequestId::new("weight-broadcast"),
                        model_layer_idx: qp_index,
                        page_index: wr_seq,
                    },
                };
                transport.post_rdma_write(op).await.with_context(|| {
                    format!(
                        "post_rdma_write qp={qp_index} dev={device_name} wr_seq={wr_seq} len={len}"
                    )
                })?;
                inflight.push_back(wr_id);
                wr_seq += 1;
                bytes_sent += len;
                sub_off += len;

                if inflight.len() >= inflight_limit {
                    let oldest = inflight.pop_front().expect("inflight non-empty");
                    let wc = transport.poll_completion(oldest).await.with_context(|| {
                        format!("poll_completion qp={qp_index} dev={device_name} wr={}", oldest.0)
                    })?;
                    if wc.bytes_written == 0 {
                        bail!("zero-byte completion on qp={qp_index} wr={}", oldest.0);
                    }
                }
            }
        }

        while let Some(wr) = inflight.pop_front() {
            let wc = transport.poll_completion(wr).await.with_context(|| {
                format!("drain poll_completion qp={qp_index} dev={device_name} wr={}", wr.0)
            })?;
            if wc.bytes_written == 0 {
                bail!("zero-byte drain completion on qp={qp_index} wr={}", wr.0);
            }
        }

        Ok(QpTransferStats {
            qp_index,
            device_name,
            bytes_sent,
            wr_count: wr_seq,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    async fn run_sender(args: CliArgs) -> Result<()> {
        let qp_count = args.qp_count.unwrap_or(args.ib_devs.len()).max(1);
        let chunk_bytes = args.chunk_mib * 1024 * 1024;
        let mr_chunk_bytes = args.mr_chunk_mib * 1024 * 1024;

        let t_src = Instant::now();
        let (payload, source_label) = if let Some(image_path) = &args.image {
            let threads = worker_thread_count().min(16);
            let (img, stats) = FlatWeightImage::load_direct_parallel(image_path, threads)
                .with_context(|| format!("load flat weight image {}", image_path.display()))?;
            println!(
                "Loaded .q4bin image {} into 2 MiB-aligned hugepage RAM: {} bytes ({:.3} GB) in {:.1} ms ({:.2} GB/s, mode={})",
                image_path.display(),
                img.data_len(),
                img.data_len() as f64 / 1e9,
                stats.elapsed_ms,
                stats.gb_per_sec,
                stats.mode
            );
            let label = image_path
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "image.q4bin".to_string());
            (SenderPayload::FlatImage(img), label)
        } else {
            let total_bytes = args.bytes.unwrap_or(DEFAULT_TOTAL_BYTES);
            let mut buf = MmapHugeAnon::new(total_bytes).context("allocate sender MmapHugeAnon")?;
            fill_deterministic_pattern_parallel(&mut buf.as_mut_slice()[..total_bytes]);
            println!(
                "Prepared deterministic hugepage weight buffer: {} bytes ({:.3} GB, 2MiB-aligned={}) in {:.1} ms",
                total_bytes,
                total_bytes as f64 / 1e9,
                (buf.as_ptr() as usize).is_multiple_of(FLAT_DATA_ALIGN),
                t_src.elapsed().as_secs_f64() * 1000.0
            );
            (
                SenderPayload::HugeAnon {
                    buf,
                    len: total_bytes,
                },
                "synthetic-qwen4-weights".to_string(),
            )
        };

        let total_bytes = payload.len();
        let t_hash = Instant::now();
        let expected_fnv1a64 = fnv1a64_full_parallel(payload.as_slice());
        println!(
            "Sender full-payload FNV-1a 64-bit checksum: {:#018x} ({:.1} ms across {} threads)",
            expected_fnv1a64,
            t_hash.elapsed().as_secs_f64() * 1000.0,
            worker_thread_count()
        );

        let stream = TcpStream::connect(&args.peer)
            .await
            .with_context(|| format!("connect to receiver TCP {}", args.peer))?;
        let (reader, mut writer) = stream.into_split();
        let mut lines = BufReader::new(reader).lines();

        let init = BroadcastInit {
            total_bytes,
            qp_count,
            mr_chunk_bytes,
            source_label,
        };
        send_json_line(&mut writer, &init).await?;

        // Register sender MRs concurrently while the receiver allocates and registers its buffer!
        let t_reg = Instant::now();
        let base_ptr_usize = payload.base_ptr_usize();
        let ib_devs = args.ib_devs.clone();
        let gid_index = args.gid_index;
        let reg_handle = tokio::task::spawn_blocking(move || {
            open_and_register_qps(
                base_ptr_usize,
                total_bytes,
                &ib_devs,
                gid_index,
                qp_count,
                mr_chunk_bytes,
            )
        });

        let receiver_ready: ReceiverReady = recv_json_line(&mut lines, "ReceiverReady").await?;
        let qps = reg_handle.await.context("join sender QP setup")??;
        let sender_reg_ms = t_reg.elapsed().as_secs_f64() * 1000.0;

        if receiver_ready.qps.len() != qps.len() {
            bail!(
                "receiver returned {} QPs, expected {}",
                receiver_ready.qps.len(),
                qps.len()
            );
        }

        for (local_qp, remote_qp) in qps.iter().zip(receiver_ready.qps.iter()) {
            if local_qp.slice.offset != remote_qp.slice_offset
                || local_qp.slice.len != remote_qp.slice_len
                || local_qp.subregions.len() != remote_qp.subregions.len()
            {
                bail!(
                    "slice/subregion geometry mismatch on QP {}",
                    local_qp.qp_index
                );
            }
            local_qp
                .transport
                .connect_qp(remote_qp.endpoint)
                .with_context(|| {
                    format!(
                        "connect sender QP {} ({} <-> {})",
                        local_qp.qp_index, local_qp.device_name, remote_qp.device_name
                    )
                })?;
        }

        let sender_ready = SenderReady {
            qps: qps
                .iter()
                .map(|q| SenderQpMeta {
                    qp_index: q.qp_index,
                    device_name: q.device_name.clone(),
                    endpoint: q.endpoint,
                })
                .collect(),
        };
        send_json_line(&mut writer, &sender_ready).await?;

        let go = lines
            .next_line()
            .await?
            .context("unexpected EOF waiting for GO")?;
        if go.trim() != "GO" {
            bail!("expected GO from receiver, got `{}`", go.trim());
        }

        println!(
            "Streaming {:.3} GB over {} QP(s) across {:?} (wr={} MiB, inflight={}, sender_reg={:.1} ms, receiver_reg={:.1} ms)...",
            total_bytes as f64 / 1e9,
            qps.len(),
            args.ib_devs,
            args.chunk_mib,
            args.inflight,
            sender_reg_ms,
            receiver_ready.alloc_and_reg_ms,
        );

        let t_wire = Instant::now();
        let mut tasks = Vec::with_capacity(qps.len());
        for (local_qp, remote_qp) in qps.iter().zip(receiver_ready.qps) {
            let transport = Arc::clone(&local_qp.transport);
            let qp_index = local_qp.qp_index;
            let device_name = local_qp.device_name.clone();
            let inflight = args.inflight;
            tasks.push(tokio::spawn(async move {
                stream_qp_slice(
                    transport,
                    qp_index,
                    device_name,
                    remote_qp.subregions,
                    chunk_bytes,
                    inflight,
                )
                .await
            }));
        }

        let mut per_qp_stats = Vec::with_capacity(tasks.len());
        for task in tasks {
            per_qp_stats.push(task.await.context("join QP stream task")??);
        }
        let sender_elapsed_ms = t_wire.elapsed().as_secs_f64() * 1000.0;

        let done = BroadcastDone {
            total_bytes,
            expected_fnv1a64,
            sender_elapsed_ms,
        };
        send_json_line(&mut writer, &done).await?;

        let reply: VerifyReply = recv_json_line(&mut lines, "VerifyReply").await?;

        for st in &per_qp_stats {
            let qp_gb_s = (st.bytes_sent as f64 / 1e9) / (st.elapsed_ms / 1000.0).max(1e-9);
            println!(
                "  QP {} ({}): {:.3} GB in {:.2} ms ({:.2} GB/s, {:.1} Gbps, {} WRs)",
                st.qp_index,
                st.device_name,
                st.bytes_sent as f64 / 1e9,
                st.elapsed_ms,
                qp_gb_s,
                qp_gb_s * 8.0,
                st.wr_count
            );
        }

        let agg_gb_s = (total_bytes as f64 / 1e9) / (sender_elapsed_ms / 1000.0).max(1e-9);
        let agg_gbps = agg_gb_s * 8.0;
        let status = if reply.verified {
            "VERIFIED"
        } else {
            "MISMATCH"
        };
        println!(
            "SENDER RESULT: bytes={} ({:.3} GB) | wire_elapsed_ms={:.2} | {:.2} GB/s ({:.1} Gbps) | receiver_elapsed_ms={:.2} | verify_ms={:.1} | checksum={:#018x} | {}",
            total_bytes,
            total_bytes as f64 / 1e9,
            sender_elapsed_ms,
            agg_gb_s,
            agg_gbps,
            reply.receiver_elapsed_ms,
            reply.verify_ms,
            reply.actual_fnv1a64,
            status
        );

        drop(qps);
        drop(payload);

        if !reply.verified {
            bail!(
                "receiver reported checksum mismatch: expected {:#018x}, got {:#018x}",
                expected_fnv1a64,
                reply.actual_fnv1a64
            );
        }
        Ok(())
    }

    pub async fn run() -> Result<()> {
        let args = parse_args()?;
        match args.role {
            Role::Receiver => run_receiver(args).await,
            Role::Sender => run_sender(args).await,
        }
    }
}

#[cfg(feature = "rdma")]
#[tokio::main]
async fn main() -> anyhow::Result<()> {
    app::run().await
}

#[cfg(not(feature = "rdma"))]
fn main() {
    eprintln!("rdma_weight_broadcast requires `--features rdma`");
    std::process::exit(1);
}

#[cfg(all(test, feature = "rdma"))]
mod tests {
    use super::app::{build_subregions, fnv1a64_full_parallel, partition_slices};
    use qwen4_weights::FLAT_DATA_ALIGN;

    #[test]
    fn partition_slices_covers_exact_21_5gb_on_2mib_boundaries() {
        let total = 21_500_000_000usize;
        for qps in [1usize, 2, 4, 8] {
            let slices = partition_slices(total, qps);
            assert_eq!(slices.len(), qps);
            let mut cursor = 0usize;
            for s in &slices {
                assert_eq!(s.offset, cursor);
                assert_eq!(s.offset % FLAT_DATA_ALIGN, 0);
                cursor += s.len;
            }
            assert_eq!(cursor, total);
        }
    }

    #[test]
    fn subregions_cover_exact_slice_within_mr_cap() {
        let slice_len = 5_375_000_000usize;
        let cap = 1024 * 1024 * 1024usize;
        let subs = build_subregions(slice_len, cap);
        assert_eq!(subs.len(), 6);
        let mut cursor = 0usize;
        for (idx, sub) in subs.iter().enumerate() {
            assert_eq!(sub.region_id as usize, idx);
            assert_eq!(sub.offset_in_slice, cursor);
            assert!(sub.len <= cap);
            cursor += sub.len;
        }
        assert_eq!(cursor, slice_len);
    }

    #[test]
    fn fnv1a64_full_parallel_detects_single_bit_flip() {
        let mut data = vec![0x5Au8; 34 * 1024 * 1024 + 13];
        let h1 = fnv1a64_full_parallel(&data);
        let h2 = fnv1a64_full_parallel(&data);
        assert_eq!(h1, h2);

        data[17 * 1024 * 1024 + 5] ^= 0x01;
        let h3 = fnv1a64_full_parallel(&data);
        assert_ne!(h1, h3);
    }
}
