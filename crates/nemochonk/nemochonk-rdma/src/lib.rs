//! Graph-safe TP=2 all-reduce for Blackwell sm_121a.
//!
//! Two ranks exchange partial tensors from pinned mapped host rings using
//! RDMA (`libibverbs` loaded via `dlopen`, RoCEv2 `RDMA_WRITE_WITH_IMM`) or a
//! TCP fallback.  The host call only enqueues a CUDA kernel; it never syncs
//! the stream and is safe inside CUDA graph capture/replay because each launch
//! derives its ring sequence number from a device-side ticket counter.

pub mod control;
mod cuda;
mod transport;
mod verbs;

use std::collections::HashMap;
use std::ffi::c_void;
use std::net::IpAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use control::{
    AllocLayout, CTRL_BYTES, DC_FLAG_IMM_WAIT_LOCAL_SENT, DC_FLAG_PEER_DONE_BARRIER,
    DC_FLAG_TAIL_FLAG_MODE, DC_FLAG_WRITE_FLAG_MODE, DC_PIPE_MIN_BYTES_INDEX,
    DC_SINGLE_RAIL_MAX_BYTES_INDEX, DEFAULT_PIPE_MIN_BYTES, GROUP_NSLOTS_OFFSET, GROUPS,
    INLINE_MAX_BYTES, StatsInner, group_ctrl_byte_offset, hist_bucket_us,
    parse_ring_budget_bytes,
};
use cuda::{Cuda, LaunchOp};
use transport::{
    ActualTransport, ProxyShared, TransportParams, parse_single_rail_max, start_transport,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TpTransport {
    Auto,
    Rdma,
    Tcp,
}

impl std::str::FromStr for TpTransport {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(TpTransport::Auto),
            "rdma" | "roce" | "verbs" => Ok(TpTransport::Rdma),
            "tcp" => Ok(TpTransport::Tcp),
            other => Err(format!(
                "unknown tp transport {:?} (expected auto|rdma|tcp)",
                other
            )),
        }
    }
}

#[derive(Clone, Debug)]
pub struct TpCollectiveConfig {
    pub rank: u32,
    pub size: u32,
    pub bind_ip: Option<IpAddr>,
    pub peer_ip: Option<IpAddr>,
    pub tcp_port: u16,
    pub ib_device: Option<String>,
    pub gid_index: Option<u32>,
    pub cubin_path: PathBuf,
    pub max_bytes: usize,
    pub transport: TpTransport,
}

/// Shape and epsilon parameters for fused all-reduce + RMSNorm collectives.
#[derive(Clone, Copy, Debug)]
pub struct RmsnormShape {
    pub rows: usize,
    pub dim: usize,
    pub eps: f32,
}

impl RmsnormShape {
    pub const fn new(rows: usize, dim: usize, eps: f32) -> Self {
        Self { rows, dim, eps }
    }
}

#[derive(Clone, Debug)]
pub struct TpStats {
    pub allreduces: u64,
    /// Number of all-gather operations (`allgather_bf16` and `allgather_bf16_rows`).
    pub allgathers: u64,
    pub bytes: u64,
    pub max_enqueue_us: f64,
    pub hist: [u64; 32],
    pub transport: &'static str,
}

#[derive(Debug, thiserror::Error)]
pub enum TpError {
    #[error("invalid config: {0}")]
    InvalidConfig(String),
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("collective size {bytes} bytes exceeds configured max_bytes {max_bytes}")]
    TooLarge { bytes: usize, max_bytes: usize },
    #[error("cuda unavailable: {0}")]
    CudaUnavailable(String),
    #[error("cuda {op} failed with code {code}")]
    Cuda { op: String, code: i32 },
    #[error("rdma unavailable: {0}")]
    RdmaUnavailable(String),
    #[error("rdma {op} failed: {msg}")]
    Rdma { op: String, msg: String },
    #[error("tcp error: {0}")]
    Tcp(String),
    #[error("handshake error: {0}")]
    Handshake(String),
    #[error("proxy error: {0}")]
    Proxy(String),
    #[error("too many distinct CUDA streams for collective ring groups")]
    TooManyStreams,
    #[error("collective proxy stopped: {0}")]
    ProxyFailed(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

struct Inner {
    cuda: Cuda,
    host_mapped: cuda::HostMapped,
    dev_ctrl: cuda::DeviceAlloc,
    shared: Arc<ProxyShared>,
    proxy_thread: Mutex<Option<JoinHandle<()>>>,
    layout: AllocLayout,
    max_bytes: usize,
    rank: u32,
    transport: ActualTransport,
    write_flag_mode: bool,
    tail_flag_mode: bool,
    stream_keys: [AtomicUsize; GROUPS],
    streams: Mutex<HashMap<usize, usize>>,
    stats: StatsInner,
}

impl Drop for Inner {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        // The TCP proxy thread drains already-published frames and then shuts
        // the socket down (which wakes its reader thread); RDMA proxies exit
        // their poll loop on stop. Joining here keeps shutdown deterministic.
        if let Ok(mut g) = self.proxy_thread.lock()
            && let Some(h) = g.take()
        {
            let _ = h.join();
        }
    }
}

pub struct TpCollective {
    inner: Arc<Inner>,
}

impl TpCollective {
    pub fn connect(cfg: TpCollectiveConfig) -> Result<Self, TpError> {
        if cfg.size != 2 {
            return Err(TpError::InvalidConfig(format!(
                "nemochonk-rdma supports size=2 only (got {})",
                cfg.size
            )));
        }
        if cfg.rank >= cfg.size {
            return Err(TpError::InvalidConfig(format!(
                "rank {} out of range for size {}",
                cfg.rank, cfg.size
            )));
        }
        if cfg.max_bytes == 0 {
            return Err(TpError::InvalidConfig("max_bytes must be > 0".into()));
        }
        if cfg.max_bytes > (1 << 26) - 256 {
            return Err(TpError::InvalidConfig(
                "max_bytes must be < 64 MiB (packed ready flag supports 26-bit length)".into(),
            ));
        }
        let ring_budget = parse_ring_budget_bytes(
            std::env::var("PERENCE_TP_RING_BUDGET_MIB").ok().as_deref(),
        );
        let layout = AllocLayout::with_budget(cfg.max_bytes, ring_budget);

        let ib_device = cfg
            .ib_device
            .clone()
            .or_else(|| std::env::var("PERENCE_TP_RDMA_DEV").ok())
            .filter(|s| !s.trim().is_empty() && !s.eq_ignore_ascii_case("auto"));
        let gid_index = cfg
            .gid_index
            .or_else(|| {
                std::env::var("PERENCE_TP_GID_INDEX")
                    .ok()
                    .and_then(|s| s.trim().parse::<u32>().ok())
            });

        let cuda = Cuda::load(&cfg.cubin_path)?;
        let host_mapped = cuda.host_alloc_mapped(layout.total_bytes)?;
        // cuMemHostAlloc memory is not guaranteed zeroed; initialize the control
        // block and publish per-group layout headers before any GPU work.
        unsafe {
            std::ptr::write_bytes(host_mapped.ptr as *mut u8, 0, CTRL_BYTES);
            for g in 0..GROUPS {
                let base = (host_mapped.ptr as *mut u8).add(group_ctrl_byte_offset(g));
                *(base.add(GROUP_NSLOTS_OFFSET) as *mut u64) = layout.nslots as u64;
            }
        }
        // Two stream groups * 512 bytes of device-side sequencing/arrival state.
        let dev_ctrl = cuda.alloc_device_zeroed(GROUPS * 512)?;
        {
            // Publish nslots (u64 index 4) and small-barrier flag (index 5) per
            // group in device scratch (fast kernel reads).
            let mut hdr = [0u64; 8];
            hdr[4] = layout.nslots as u64;
            let bytes = unsafe {
                std::slice::from_raw_parts(hdr.as_ptr() as *const u8, hdr.len() * 8)
            };
            for g in 0..GROUPS {
                cuda.write_device_bytes(dev_ctrl.ptr + (g * 512) as u64, bytes)?;
            }
        }

        let start = start_transport(&TransportParams {
            rank: cfg.rank,
            size: cfg.size,
            bind_ip: cfg.bind_ip,
            peer_ip: cfg.peer_ip,
            tcp_port: cfg.tcp_port,
            ib_device: ib_device.as_deref(),
            gid_index,
            transport: cfg.transport,
            host_base: host_mapped.ptr as *mut u8,
            layout,
        })?;
        let mut mode_flags = match start.kind {
            ActualTransport::Tcp => {
                DC_FLAG_PEER_DONE_BARRIER | DC_FLAG_IMM_WAIT_LOCAL_SENT
            }
            ActualTransport::Rdma if start.write_flag_mode => DC_FLAG_WRITE_FLAG_MODE,
            ActualTransport::Rdma if layout.nslots <= 1 => {
                DC_FLAG_PEER_DONE_BARRIER | DC_FLAG_IMM_WAIT_LOCAL_SENT
            }
            ActualTransport::Rdma => 0,
        };
        if start.tail_flag_mode {
            mode_flags |= DC_FLAG_TAIL_FLAG_MODE;
        }
        let pipe_min_bytes = Self::parse_pipe_min_bytes(
            std::env::var("PERENCE_TP_PIPE_MIN_KIB").ok().as_deref(),
        );
        let single_rail_max = parse_single_rail_max();
        // Start by polling only stream group 0 until a second CUDA stream registers.
        start.shared.active_groups.store(1, Ordering::Release);
        {
            let mut hdr = [0u64; 8];
            hdr[4] = layout.nslots as u64;
            hdr[5] = mode_flags;
            hdr[DC_PIPE_MIN_BYTES_INDEX] = pipe_min_bytes as u64;
            hdr[DC_SINGLE_RAIL_MAX_BYTES_INDEX] = single_rail_max as u64;
            let bytes = unsafe {
                std::slice::from_raw_parts(hdr.as_ptr() as *const u8, hdr.len() * 8)
            };
            for g in 0..GROUPS {
                cuda.write_device_bytes(dev_ctrl.ptr + (g * 512) as u64, bytes)?;
            }
        }

        let inner = Arc::new(Inner {
            cuda,
            host_mapped,
            dev_ctrl,
            shared: start.shared,
            proxy_thread: Mutex::new(Some(start.proxy_thread)),
            layout,
            max_bytes: cfg.max_bytes,
            rank: cfg.rank,
            transport: start.kind,
            write_flag_mode: start.write_flag_mode,
            tail_flag_mode: start.tail_flag_mode,
            stream_keys: std::array::from_fn(|_| AtomicUsize::new(usize::MAX)),
            streams: Mutex::new(HashMap::new()),
            stats: StatsInner::default(),
        });
        Ok(Self { inner })
    }

    fn parse_pipe_min_bytes(raw: Option<&str>) -> usize {
        raw.and_then(|s| s.trim().parse::<usize>().ok())
            .map(|kib| kib.saturating_mul(1024).max(64 * 1024))
            .unwrap_or(DEFAULT_PIPE_MIN_BYTES)
    }

    fn group_for_stream(&self, stream: *mut c_void) -> Result<usize, TpError> {
        let key = stream as usize;
        // Lock-free hot path: 0 mutex overhead on steady-state decode/prefill calls.
        for g in 0..GROUPS {
            if self.inner.stream_keys[g].load(Ordering::Acquire) == key {
                return Ok(g);
            }
        }
        let mut map = self
            .inner
            .streams
            .lock()
            .map_err(|_| TpError::ProxyFailed("streams lock poisoned".into()))?;
        if let Some(&g) = map.get(&key) {
            return Ok(g);
        }
        if map.len() >= GROUPS {
            return Err(TpError::TooManyStreams);
        }
        let g = map.len();
        map.insert(key, g);
        self.inner
            .shared
            .active_groups
            .fetch_max(g + 1, Ordering::Release);
        self.inner.stream_keys[g].store(key, Ordering::Release);
        Ok(g)
    }

    fn grid_for_bytes(bytes: usize) -> u32 {
        if bytes <= 32 * 1024 {
            // Avoid multi-CTA atomicAdd/dc_peer_go barrier tax on C=1 & MTP d=1..3 (<=24 KiB).
            1
        } else if bytes <= 64 * 1024 {
            4
        } else if bytes <= 128 * 1024 {
            12
        } else if bytes <= 256 * 1024 {
            24
        } else {
            48
        }
    }

    fn rmsnorm_grid(rows: usize, wire_bytes: usize) -> u32 {
        if wire_bytes <= 16 * 1024 {
            1
        } else {
            (rows as u32).clamp(1, 48)
        }
    }

    fn block_threads_for(grid_blocks: u32, payload_bytes: usize, is_inline: bool) -> u32 {
        if is_inline {
            32
        } else if grid_blocks == 1 && payload_bytes <= 8 * 1024 {
            256
        } else {
            control::BLOCK_THREADS as u32
        }
    }

    fn fp8_blk32_wire_bytes(numel: usize) -> Result<usize, TpError> {
        let nblk = numel.div_ceil(32);
        nblk.checked_mul(34)
            .ok_or_else(|| TpError::InvalidArgument("fp8 blk32 numel overflow".into()))
    }

    unsafe fn enqueue(
        &self,
        stream: *mut c_void,
        payload_bytes: usize,
        grid_blocks: u32,
        op: LaunchOp,
    ) -> Result<(), TpError> {
        let inner = &self.inner;
        if inner.shared.fatal.load(Ordering::Acquire) {
            let msg = inner
                .shared
                .fatal_msg
                .lock()
                .ok()
                .and_then(|g| g.clone())
                .unwrap_or_else(|| "transport error".into());
            return Err(TpError::ProxyFailed(msg));
        }
        if payload_bytes > inner.max_bytes {
            return Err(TpError::TooLarge {
                bytes: payload_bytes,
                max_bytes: inner.max_bytes,
            });
        }
        let group = self.group_for_stream(stream)?;
        let stride = inner.layout.slot_stride;
        let ctrl_dev = inner.host_mapped.dev_ptr + group_ctrl_byte_offset(group) as u64;
        let send_dev = inner.host_mapped.dev_ptr
            + inner.layout.send_offset as u64
            + (group * inner.layout.nslots * stride) as u64;
        let recv_dev = inner.host_mapped.dev_ptr
            + inner.layout.recv_offset as u64
            + (group * inner.layout.nslots * stride) as u64;
        let t0 = Instant::now();
        let is_inline = matches!(op, LaunchOp::AllgatherInline { .. });
        let block_threads = match op {
            LaunchOp::Rmsnorm { .. } => 256,
            _ => Self::block_threads_for(grid_blocks, payload_bytes, is_inline),
        };
        inner.cuda.launch(&cuda::LaunchParams {
            stream: stream as cuda::CuStream,
            block_threads,
            op,
            ctrl_addr: ctrl_dev,
            send_addr: send_dev,
            recv_addr: recv_dev,
            devctrl_addr: inner.dev_ctrl.ptr + (group * 512) as u64,
            slot_stride: stride as u64,
        })?;
        let ns = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        inner.stats.allreduces.fetch_add(1, Ordering::Relaxed);
        inner
            .stats
            .bytes
            .fetch_add(payload_bytes as u64, Ordering::Relaxed);
        let us = ns / 1000;
        let bucket = hist_bucket_us(us);
        inner.stats.hist[bucket].fetch_add(1, Ordering::Relaxed);
        inner
            .stats
            .max_enqueue_ns
            .fetch_max(ns, Ordering::Relaxed);
        Ok(())
    }

    unsafe fn allreduce_impl(
        &self,
        dev_ptr: u64,
        numel: usize,
        stream: *mut c_void,
        is_f32: bool,
    ) -> Result<(), TpError> {
        if numel == 0 {
            return Ok(());
        }
        let elem = if is_f32 { 4usize } else { 2usize };
        let bytes = numel
            .checked_mul(elem)
            .ok_or_else(|| TpError::InvalidArgument("numel overflow".into()))?;
        let grid = Self::grid_for_bytes(bytes);
        unsafe {
            self.enqueue(
                stream,
                bytes,
                grid,
                LaunchOp::Allreduce {
                    data_addr: dev_ptr,
                    numel: numel as u64,
                    is_f32,
                    grid_blocks: grid,
                },
            )
        }
    }

    /// Fused F32 all-reduce (RNE cast epilogue) writing BF16 to `dst_bf16`.
    /// `src_f32` and `dst_bf16` must not overlap; `numel` is the element count
    /// in both `src_f32` (F32, 4*numel bytes) and `dst_bf16` (BF16, 2*numel bytes).
    ///
    /// # Safety
    /// Pointers must be valid device pointers in the current CUDA context and
    /// `stream` a valid stream handle; buffers must stay alive until the stream
    /// completes.
    pub unsafe fn allreduce_sum_f32_to_bf16(
        &self,
        dst_bf16: u64,
        src_f32: u64,
        numel: usize,
        stream: *mut c_void,
    ) -> Result<(), TpError> {
        if numel == 0 {
            return Ok(());
        }
        let bytes = numel
            .checked_mul(4)
            .ok_or_else(|| TpError::InvalidArgument("numel overflow".into()))?;
        let grid = Self::grid_for_bytes(bytes);
        unsafe {
            self.enqueue(
                stream,
                bytes,
                grid,
                LaunchOp::Fused {
                    dst_addr: dst_bf16,
                    src_addr: src_f32,
                    numel: numel as u64,
                    grid_blocks: grid,
                },
            )
        }
    }

    /// Fused F32 all-reduce (RNE cast epilogue) writing BF16 to `dst_bf16`
    /// using BF16 on the wire (2x less wire and UMA traffic than FP32). Both
    /// ranks round `src_f32` to BF16 before staging so sums are bit-identical
    /// across ranks. `src_f32` and `dst_bf16` must not overlap.
    ///
    /// # Safety
    /// Pointers must be valid device pointers in the current CUDA context and
    /// `stream` a valid stream handle; buffers must stay alive until the stream
    /// completes.
    pub unsafe fn allreduce_sum_f32_to_bf16_wire_bf16(
        &self,
        dst_bf16: u64,
        src_f32: u64,
        numel: usize,
        stream: *mut c_void,
    ) -> Result<(), TpError> {
        if numel == 0 {
            return Ok(());
        }
        let wire_bytes = numel
            .checked_mul(2)
            .ok_or_else(|| TpError::InvalidArgument("numel overflow".into()))?;
        let grid = Self::grid_for_bytes(wire_bytes);
        unsafe {
            self.enqueue(
                stream,
                wire_bytes,
                grid,
                LaunchOp::FusedWireBf16 {
                    dst_addr: dst_bf16,
                    src_addr: src_f32,
                    numel: numel as u64,
                    grid_blocks: grid,
                },
            )
        }
    }

    /// Fused BF16 all-reduce + per-row RMSNorm writing BF16 to `dst_bf16`
    /// (2 B/elem wire, matches `nc_f32_vec_to_rmsnorm_bf16` exact BF16-round-then-RMSNorm
    /// semantics). `src_bf16` may alias `dst_bf16`. `rows * dim * 2` must fit `max_bytes`.
    ///
    /// # Safety
    /// Pointers must be valid device pointers in the current CUDA context and
    /// `stream` a valid stream handle; buffers must stay alive until the stream
    /// completes.
    pub unsafe fn allreduce_sum_bf16_rmsnorm_bf16(
        &self,
        dst_bf16: u64,
        src_bf16: u64,
        norm_w_f32: u64,
        shape: RmsnormShape,
        stream: *mut c_void,
    ) -> Result<(), TpError> {
        if shape.rows == 0 || shape.dim == 0 {
            return Ok(());
        }
        let numel = shape
            .rows
            .checked_mul(shape.dim)
            .ok_or_else(|| TpError::InvalidArgument("rows*dim overflow".into()))?;
        let wire_bytes = numel
            .checked_mul(2)
            .ok_or_else(|| TpError::InvalidArgument("rows*dim*2 overflow".into()))?;
        let grid = Self::rmsnorm_grid(shape.rows, wire_bytes);
        unsafe {
            self.enqueue(
                stream,
                wire_bytes,
                grid,
                LaunchOp::Rmsnorm {
                    dst_addr: dst_bf16,
                    src_addr: src_bf16,
                    norm_w_addr: norm_w_f32,
                    rows: shape.rows as u64,
                    dim: shape.dim as u64,
                    eps: shape.eps,
                    is_src_f32: false,
                    grid_blocks: grid,
                },
            )
        }
    }

    /// Fused F32-input all-reduce (BF16 on the wire, 2 B/elem) + per-row RMSNorm
    /// writing BF16 to `dst_bf16`.
    ///
    /// # Safety
    /// Pointers must be valid device pointers in the current CUDA context and
    /// `stream` a valid stream handle; buffers must stay alive until the stream
    /// completes.
    pub unsafe fn allreduce_sum_f32_to_rmsnorm_bf16(
        &self,
        dst_bf16: u64,
        src_f32: u64,
        norm_w_f32: u64,
        shape: RmsnormShape,
        stream: *mut c_void,
    ) -> Result<(), TpError> {
        if shape.rows == 0 || shape.dim == 0 {
            return Ok(());
        }
        let numel = shape
            .rows
            .checked_mul(shape.dim)
            .ok_or_else(|| TpError::InvalidArgument("rows*dim overflow".into()))?;
        let wire_bytes = numel
            .checked_mul(2)
            .ok_or_else(|| TpError::InvalidArgument("rows*dim*2 overflow".into()))?;
        let grid = Self::rmsnorm_grid(shape.rows, wire_bytes);
        unsafe {
            self.enqueue(
                stream,
                wire_bytes,
                grid,
                LaunchOp::Rmsnorm {
                    dst_addr: dst_bf16,
                    src_addr: src_f32,
                    norm_w_addr: norm_w_f32,
                    rows: shape.rows as u64,
                    dim: shape.dim as u64,
                    eps: shape.eps,
                    is_src_f32: true,
                    grid_blocks: grid,
                },
            )
        }
    }

    /// Opt-in FP8 E4M3 block-32 quantized wire all-reduce for large prefill
    /// payloads (`34` bytes per `32` floats = `1.0625 B/elem` wire). Both ranks
    /// reconstruct from quantized `(e4m3fn, fp16_scale)` pairs so sums stay
    /// bit-identical across ranks. `src_f32` may alias `dst_f32`.
    ///
    /// # Safety
    /// Pointers must be valid device pointers in the current CUDA context and
    /// `stream` a valid stream handle; buffers must stay alive until the stream
    /// completes.
    pub unsafe fn allreduce_sum_f32_wire_fp8_blk32(
        &self,
        dst_f32: u64,
        src_f32: u64,
        numel: usize,
        stream: *mut c_void,
    ) -> Result<(), TpError> {
        if numel == 0 {
            return Ok(());
        }
        let wire_bytes = Self::fp8_blk32_wire_bytes(numel)?;
        let grid = Self::grid_for_bytes(wire_bytes);
        unsafe {
            self.enqueue(
                stream,
                wire_bytes,
                grid,
                LaunchOp::Fp8Blk32 {
                    dst_addr: dst_f32,
                    src_addr: src_f32,
                    numel: numel as u64,
                    grid_blocks: grid,
                },
            )
        }
    }

    /// Opt-in FP8 E4M3 block-32 quantized wire all-reduce for BF16 tensors
    /// (`34` bytes per `32` elements = `1.0625 B/elem` wire, `1.88x` smaller
    /// than BF16 wire). Both ranks reconstruct from quantized `(e4m3fn, fp16_scale)`
    /// pairs so sums stay bit-identical across ranks. `src_bf16` may alias `dst_bf16`.
    ///
    /// # Safety
    /// Pointers must be valid device pointers in the current CUDA context and
    /// `stream` a valid stream handle; buffers must stay alive until the stream
    /// completes.
    pub unsafe fn allreduce_sum_bf16_wire_fp8_blk32(
        &self,
        dst_bf16: u64,
        src_bf16: u64,
        numel: usize,
        stream: *mut c_void,
    ) -> Result<(), TpError> {
        if numel == 0 {
            return Ok(());
        }
        let wire_bytes = Self::fp8_blk32_wire_bytes(numel)?;
        let grid = Self::grid_for_bytes(wire_bytes);
        unsafe {
            self.enqueue(
                stream,
                wire_bytes,
                grid,
                LaunchOp::Fp8Blk32Bf16 {
                    dst_addr: dst_bf16,
                    src_addr: src_bf16,
                    numel: numel as u64,
                    grid_blocks: grid,
                },
            )
        }
    }

    /// Opt-in fused F32-input, BF16-output all-reduce using FP8 E4M3 block-32
    /// on the wire (`34` bytes per `32` elements = `1.0625 B/elem`). Avoids a
    /// separate `f32 -> bf16` conversion kernel on prefill. `src_f32` and
    /// `dst_bf16` must not overlap.
    ///
    /// # Safety
    /// Pointers must be valid device pointers in the current CUDA context and
    /// `stream` a valid stream handle; buffers must stay alive until the stream
    /// completes.
    pub unsafe fn allreduce_sum_f32_to_bf16_wire_fp8_blk32(
        &self,
        dst_bf16: u64,
        src_f32: u64,
        numel: usize,
        stream: *mut c_void,
    ) -> Result<(), TpError> {
        if numel == 0 {
            return Ok(());
        }
        let wire_bytes = Self::fp8_blk32_wire_bytes(numel)?;
        let grid = Self::grid_for_bytes(wire_bytes);
        unsafe {
            self.enqueue(
                stream,
                wire_bytes,
                grid,
                LaunchOp::Fp8Blk32F32ToBf16 {
                    dst_addr: dst_bf16,
                    src_addr: src_f32,
                    numel: numel as u64,
                    grid_blocks: grid,
                },
            )
        }
    }

    /// Single-shot tiny inline all-gather (`1..=1024` bytes per rank) using
    /// 1 warp, 1 rail, and `IBV_SEND_INLINE` when `bytes_per_rank <= max_inline_data`.
    /// `dst` receives `[rank0_bytes | rank1_bytes]` and may alias `src`.
    ///
    /// # Safety
    /// Pointers must be valid device pointers in the current CUDA context and
    /// `stream` a valid stream handle; buffers must stay alive until the stream
    /// completes.
    pub unsafe fn allgather_inline_bytes(
        &self,
        dst: u64,
        src: u64,
        bytes_per_rank: usize,
        stream: *mut c_void,
    ) -> Result<(), TpError> {
        if bytes_per_rank == 0 {
            return Ok(());
        }
        if bytes_per_rank > INLINE_MAX_BYTES {
            return Err(TpError::InvalidArgument(format!(
                "bytes_per_rank {} exceeds inline limit {}",
                bytes_per_rank, INLINE_MAX_BYTES
            )));
        }
        unsafe {
            self.enqueue(
                stream,
                bytes_per_rank,
                1,
                LaunchOp::AllgatherInline {
                    dst_addr: dst,
                    src_addr: src,
                    bytes_per_rank: bytes_per_rank as u64,
                    rank: self.inner.rank as i32,
                },
            )?;
        }
        self.inner
            .stats
            .allgathers
            .fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Two-rank BF16 all-gather.  `numel_per_rank` BF16 elements from `src_bf16`
    /// on each rank are gathered so `dst_bf16` receives rank0's slice followed
    /// by rank1's slice (2*numel_per_rank BF16 elements total). `src_bf16` may
    /// alias `dst_bf16`.
    ///
    /// # Safety
    /// Pointers must be valid device pointers in the current CUDA context and
    /// `stream` a valid stream handle; buffers must stay alive until the stream
    /// completes.
    pub unsafe fn allgather_bf16(
        &self,
        dst_bf16: u64,
        src_bf16: u64,
        numel_per_rank: usize,
        stream: *mut c_void,
    ) -> Result<(), TpError> {
        if numel_per_rank == 0 {
            return Ok(());
        }
        let bytes = numel_per_rank
            .checked_mul(2)
            .ok_or_else(|| TpError::InvalidArgument("numel overflow".into()))?;
        let grid = Self::grid_for_bytes(bytes);
        unsafe {
            self.enqueue(
                stream,
                bytes,
                grid,
                LaunchOp::Allgather {
                    dst_addr: dst_bf16,
                    src_addr: src_bf16,
                    numel: numel_per_rank as u64,
                    rank: self.inner.rank as i32,
                    grid_blocks: grid,
                },
            )?;
        }
        self.inner
            .stats
            .allgathers
            .fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Row-interleaved BF16 all-gather. Each rank supplies contiguous
    /// `src_bf16` of shape `[rows, local_cols]`; after the collective each
    /// rank's contiguous `dst_bf16` of shape `[rows, 2 * local_cols]` holds
    /// rank0's `local_cols` in columns `[0, local_cols)` and rank1's in
    /// `[local_cols, 2 * local_cols)` for every row. `dst_bf16` may alias
    /// `src_bf16`. `bytes = rows * local_cols * 2` must fit `max_bytes`.
    ///
    /// # Safety
    /// Pointers must be valid device pointers in the current CUDA context and
    /// `stream` a valid stream handle; buffers must stay alive until the stream
    /// completes.
    pub unsafe fn allgather_bf16_rows(
        &self,
        dst_bf16: u64,
        src_bf16: u64,
        rows: usize,
        local_cols: usize,
        stream: *mut c_void,
    ) -> Result<(), TpError> {
        if rows == 0 || local_cols == 0 {
            return Ok(());
        }
        let numel = rows
            .checked_mul(local_cols)
            .ok_or_else(|| TpError::InvalidArgument("rows*local_cols overflow".into()))?;
        let bytes = numel
            .checked_mul(2)
            .ok_or_else(|| TpError::InvalidArgument("rows*local_cols*2 overflow".into()))?;
        let grid = Self::grid_for_bytes(bytes);
        unsafe {
            self.enqueue(
                stream,
                bytes,
                grid,
                LaunchOp::AllgatherRows {
                    dst_addr: dst_bf16,
                    src_addr: src_bf16,
                    rows: rows as u64,
                    local_cols: local_cols as u64,
                    rank: self.inner.rank as i32,
                    grid_blocks: grid,
                },
            )?;
        }
        self.inner
            .stats
            .allgathers
            .fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Enqueue an in-place BF16 all-reduce sum on `stream`.  Never synchronizes
    /// the host with the GPU and is valid inside CUDA graph capture.
    ///
    /// # Safety
    /// `dev_ptr` must be a valid device pointer to `numel` BF16 elements in the
    /// current CUDA context, and `stream` must be a valid CUDA stream handle for
    /// that context.  The buffer must not be freed or mutated outside this stream
    /// until all enqueued collectives on it have completed.
    pub unsafe fn allreduce_sum_bf16(
        &self,
        dev_ptr: u64,
        numel: usize,
        stream: *mut c_void,
    ) -> Result<(), TpError> {
        unsafe { self.allreduce_impl(dev_ptr, numel, stream, false) }
    }

    /// Enqueue an in-place F32 all-reduce sum on `stream`.
    ///
    /// # Safety
    /// `dev_ptr` must be a valid device pointer to `numel` F32 elements in the
    /// current CUDA context, and `stream` must be a valid CUDA stream handle for
    /// that context.  The buffer must not be freed or mutated outside this stream
    /// until all enqueued collectives on it have completed.
    pub unsafe fn allreduce_sum_f32(
        &self,
        dev_ptr: u64,
        numel: usize,
        stream: *mut c_void,
    ) -> Result<(), TpError> {
        unsafe { self.allreduce_impl(dev_ptr, numel, stream, true) }
    }

    pub fn stats(&self) -> TpStats {
        let s = &self.inner.stats;
        let mut hist = [0u64; 32];
        for (i, slot) in s.hist.iter().enumerate() {
            hist[i] = slot.load(Ordering::Relaxed);
        }
        TpStats {
            allreduces: s.allreduces.load(Ordering::Relaxed),
            allgathers: s.allgathers.load(Ordering::Relaxed),
            bytes: s.bytes.load(Ordering::Relaxed),
            max_enqueue_us: s.max_enqueue_ns.load(Ordering::Relaxed) as f64 / 1000.0,
            hist,
            transport: match self.inner.transport {
                ActualTransport::Rdma => "rdma",
                ActualTransport::Tcp => "tcp",
            },
        }
    }

    pub fn proxy_cpu(&self) -> Option<usize> {
        self.inner.shared.proxy_cpu
    }

    pub fn ring_slots(&self) -> usize {
        self.inner.layout.nslots
    }

    pub fn transport_name(&self) -> &'static str {
        match self.inner.transport {
            ActualTransport::Rdma => "rdma",
            ActualTransport::Tcp => "tcp",
        }
    }

    pub fn flag_mode_name(&self) -> &'static str {
        if self.inner.tail_flag_mode {
            "tail_flag"
        } else if self.inner.write_flag_mode {
            "write_flag"
        } else {
            "imm"
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;

    #[test]
    fn public_handle_is_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<TpCollective>();
        assert_send_sync::<TpStats>();
        assert_send_sync::<TpError>();
        assert_send_sync::<TpCollectiveConfig>();
    }

    #[test]
    fn rows_shape_overflow_guards() {
        assert!(1usize.checked_mul(768).and_then(|n| n.checked_mul(2)).is_some());
        assert_eq!(2048usize * 2048 * 2, 8 * 1024 * 1024);
        assert!(usize::MAX.checked_mul(2).is_none());
    }

    #[test]
    fn parses_transport_names() {
        assert_eq!(TpTransport::from_str("auto").unwrap(), TpTransport::Auto);
        assert_eq!(TpTransport::from_str("rdma").unwrap(), TpTransport::Rdma);
        assert_eq!(TpTransport::from_str("TCP").unwrap(), TpTransport::Tcp);
        assert!(TpTransport::from_str("udp").is_err());
    }

    #[test]
    fn fp8_blk32_wire_and_grid_sizing() {
        assert_eq!(TpCollective::fp8_blk32_wire_bytes(0).unwrap(), 0);
        assert_eq!(TpCollective::fp8_blk32_wire_bytes(32).unwrap(), 34);
        assert_eq!(TpCollective::fp8_blk32_wire_bytes(33).unwrap(), 68);
        assert_eq!(TpCollective::grid_for_bytes(6 * 1024), 1);
        assert_eq!(TpCollective::grid_for_bytes(24 * 1024), 1);
        assert_eq!(TpCollective::grid_for_bytes(32 * 1024), 1);
        assert_eq!(TpCollective::grid_for_bytes(48 * 1024), 4);
        assert_eq!(TpCollective::grid_for_bytes(96 * 1024), 12);
        assert_eq!(TpCollective::grid_for_bytes(256 * 1024), 24);
        assert_eq!(TpCollective::grid_for_bytes(384 * 1024), 48);
        assert_eq!(TpCollective::grid_for_bytes(1024 * 1024), 48);
        assert_eq!(TpCollective::grid_for_bytes(4 * 1024 * 1024), 48);
        assert_eq!(TpCollective::block_threads_for(1, 6 * 1024, false), 256);
        assert_eq!(TpCollective::block_threads_for(1, 24 * 1024, false), 512);
        assert_eq!(TpCollective::block_threads_for(1, 64, true), 32);
        assert_eq!(TpCollective::rmsnorm_grid(4, 4 * 768 * 2), 1);
        assert_eq!(TpCollective::rmsnorm_grid(16, 16 * 768 * 2), 16);
        assert_eq!(TpCollective::rmsnorm_grid(64, 64 * 768 * 2), 48);
        assert_eq!(TpCollective::parse_pipe_min_bytes(None), DEFAULT_PIPE_MIN_BYTES);
        assert_eq!(TpCollective::parse_pipe_min_bytes(Some("192")), 192 * 1024);
        assert_eq!(TpCollective::parse_pipe_min_bytes(Some("8")), 64 * 1024);
        let s = RmsnormShape::new(4, 768, 1e-6);
        assert_eq!((s.rows, s.dim), (4, 768));
        // Confirm bf16 and fused f32->bf16 fp8_blk32 method signatures exist and preserve Send+Sync contract.
        let _: unsafe fn(&TpCollective, u64, u64, usize, *mut c_void) -> Result<(), TpError> =
            TpCollective::allreduce_sum_bf16_wire_fp8_blk32;
        let _: unsafe fn(&TpCollective, u64, u64, usize, *mut c_void) -> Result<(), TpError> =
            TpCollective::allreduce_sum_f32_to_bf16_wire_fp8_blk32;
    }
}
