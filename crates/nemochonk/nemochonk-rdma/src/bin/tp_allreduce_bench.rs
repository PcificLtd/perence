//! TP=2 all-reduce latency benchmark and graph-replay correctness check.
//!
//! Usage:
//!   tp_allreduce_bench --rank 0 --ip 10.10.2.1 --peer 10.10.2.2 --port 18775 \
//!       --cubin target/tp_allreduce_sm121a.cubin \
//!       --sizes 4KiB,16KiB,1MiB,4MiB --iters 5000 --mode rdma

use std::ffi::{CString, c_char, c_int, c_void};
use std::net::IpAddr;
use std::path::PathBuf;
use std::ptr;

use nemochonk_rdma::{RmsnormShape, TpCollective, TpCollectiveConfig, TpTransport};

const RTLD_LAZY: c_int = 1;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

#[derive(Clone)]
struct Cuda {
    _lib: *mut c_void,
    init: unsafe extern "C" fn(u32) -> i32,
    device_get: unsafe extern "C" fn(*mut i32, i32) -> i32,
    primary_retain: unsafe extern "C" fn(*mut *mut c_void, i32) -> i32,
    ctx_set: unsafe extern "C" fn(*mut c_void) -> i32,
    mem_alloc: unsafe extern "C" fn(*mut u64, usize) -> i32,
    mem_free: unsafe extern "C" fn(u64) -> i32,
    memcpy_htod: unsafe extern "C" fn(u64, *const c_void, usize) -> i32,
    memcpy_dtoh: unsafe extern "C" fn(*mut c_void, u64, usize) -> i32,
    memcpy_dtod_async: unsafe extern "C" fn(u64, u64, usize, *mut c_void) -> i32,
    stream_create: unsafe extern "C" fn(*mut *mut c_void, u32) -> i32,
    stream_destroy: unsafe extern "C" fn(*mut c_void) -> i32,
    stream_sync: unsafe extern "C" fn(*mut c_void) -> i32,
    event_create: unsafe extern "C" fn(*mut *mut c_void, u32) -> i32,
    event_record: unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32,
    event_elapsed: unsafe extern "C" fn(*mut f32, *mut c_void, *mut c_void) -> i32,
    event_destroy: unsafe extern "C" fn(*mut c_void) -> i32,
    stream_begin_capture: unsafe extern "C" fn(*mut c_void, u32) -> i32,
    stream_end_capture: unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32,
    graph_instantiate: unsafe extern "C" fn(*mut *mut c_void, *mut c_void, u64) -> i32,
    graph_launch: unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32,
    graph_destroy: unsafe extern "C" fn(*mut c_void) -> i32,
    graph_exec_destroy: unsafe extern "C" fn(*mut c_void) -> i32,
}

fn load_sym<T>(lib: *mut c_void, names: &[&str]) -> Result<T, String> {
    for name in names {
        let c = CString::new(*name).unwrap();
        let p = unsafe { dlsym(lib, c.as_ptr()) };
        if !p.is_null() {
            return Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) });
        }
    }
    Err(format!("missing libcuda symbol {:?}", names))
}

fn ck(op: &str, rc: i32) -> Result<(), String> {
    if rc == 0 {
        Ok(())
    } else {
        Err(format!("{} failed with CUDA code {}", op, rc))
    }
}

impl Cuda {
    fn load_and_init() -> Result<Self, String> {
        let name = CString::new("libcuda.so.1").unwrap();
        let lib = unsafe { dlopen(name.as_ptr(), RTLD_LAZY) };
        if lib.is_null() {
            return Err("failed to dlopen libcuda.so.1".into());
        }
        macro_rules! load {
            ($ty:ty, $($n:literal),+) => {
                load_sym::<$ty>(lib, &[$($n),+])?
            };
        }
        let c = Cuda {
            _lib: lib,
            init: load!(unsafe extern "C" fn(u32) -> i32, "cuInit"),
            device_get: load!(unsafe extern "C" fn(*mut i32, i32) -> i32, "cuDeviceGet"),
            primary_retain: load!(
                unsafe extern "C" fn(*mut *mut c_void, i32) -> i32,
                "cuDevicePrimaryCtxRetain"
            ),
            ctx_set: load!(unsafe extern "C" fn(*mut c_void) -> i32, "cuCtxSetCurrent"),
            mem_alloc: load!(
                unsafe extern "C" fn(*mut u64, usize) -> i32,
                "cuMemAlloc_v2",
                "cuMemAlloc"
            ),
            mem_free: load!(
                unsafe extern "C" fn(u64) -> i32,
                "cuMemFree_v2",
                "cuMemFree"
            ),
            memcpy_htod: load!(
                unsafe extern "C" fn(u64, *const c_void, usize) -> i32,
                "cuMemcpyHtoD_v2",
                "cuMemcpyHtoD"
            ),
            memcpy_dtoh: load!(
                unsafe extern "C" fn(*mut c_void, u64, usize) -> i32,
                "cuMemcpyDtoH_v2",
                "cuMemcpyDtoH"
            ),
            memcpy_dtod_async: load!(
                unsafe extern "C" fn(u64, u64, usize, *mut c_void) -> i32,
                "cuMemcpyDtoDAsync_v2",
                "cuMemcpyDtoDAsync"
            ),
            stream_create: load!(
                unsafe extern "C" fn(*mut *mut c_void, u32) -> i32,
                "cuStreamCreate"
            ),
            stream_destroy: load!(
                unsafe extern "C" fn(*mut c_void) -> i32,
                "cuStreamDestroy_v2",
                "cuStreamDestroy"
            ),
            stream_sync: load!(
                unsafe extern "C" fn(*mut c_void) -> i32,
                "cuStreamSynchronize"
            ),
            event_create: load!(
                unsafe extern "C" fn(*mut *mut c_void, u32) -> i32,
                "cuEventCreate"
            ),
            event_record: load!(
                unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32,
                "cuEventRecord"
            ),
            event_elapsed: load!(
                unsafe extern "C" fn(*mut f32, *mut c_void, *mut c_void) -> i32,
                "cuEventElapsedTime"
            ),
            event_destroy: load!(
                unsafe extern "C" fn(*mut c_void) -> i32,
                "cuEventDestroy_v2",
                "cuEventDestroy"
            ),
            stream_begin_capture: load!(
                unsafe extern "C" fn(*mut c_void, u32) -> i32,
                "cuStreamBeginCapture_v2",
                "cuStreamBeginCapture"
            ),
            stream_end_capture: load!(
                unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32,
                "cuStreamEndCapture"
            ),
            graph_instantiate: load!(
                unsafe extern "C" fn(*mut *mut c_void, *mut c_void, u64) -> i32,
                "cuGraphInstantiateWithFlags"
            ),
            graph_launch: load!(
                unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32,
                "cuGraphLaunch"
            ),
            graph_destroy: load!(
                unsafe extern "C" fn(*mut c_void) -> i32,
                "cuGraphDestroy"
            ),
            graph_exec_destroy: load!(
                unsafe extern "C" fn(*mut c_void) -> i32,
                "cuGraphExecDestroy"
            ),
        };
        unsafe {
            let _ = (c.init)(0);
            let mut dev: i32 = 0;
            ck("cuDeviceGet", (c.device_get)(&mut dev, 0))?;
            let mut ctx: *mut c_void = ptr::null_mut();
            ck("cuDevicePrimaryCtxRetain", (c.primary_retain)(&mut ctx, dev))?;
            ck("cuCtxSetCurrent", (c.ctx_set)(ctx))?;
        }
        Ok(c)
    }

    fn alloc(&self, bytes: usize) -> Result<u64, String> {
        let mut p: u64 = 0;
        ck("cuMemAlloc", unsafe { (self.mem_alloc)(&mut p, bytes) })?;
        Ok(p)
    }
    fn free(&self, p: u64) {
        if p != 0 {
            let _ = unsafe { (self.mem_free)(p) };
        }
    }
    fn htod(&self, dst: u64, host: *const c_void, bytes: usize) -> Result<(), String> {
        ck("cuMemcpyHtoD", unsafe { (self.memcpy_htod)(dst, host, bytes) })
    }
    fn dtoh(&self, dst: *mut c_void, src: u64, bytes: usize) -> Result<(), String> {
        ck("cuMemcpyDtoH", unsafe { (self.memcpy_dtoh)(dst, src, bytes) })
    }
    fn stream(&self) -> Result<*mut c_void, String> {
        let mut s: *mut c_void = ptr::null_mut();
        ck("cuStreamCreate", unsafe { (self.stream_create)(&mut s, 0) })?;
        Ok(s)
    }
    fn synchronize(&self, s: *mut c_void) -> Result<(), String> {
        ck("cuStreamSynchronize", unsafe { (self.stream_sync)(s) })
    }
    fn destroy_stream(&self, s: *mut c_void) {
        if !s.is_null() {
            let _ = unsafe { (self.stream_destroy)(s) };
        }
    }
}

fn parse_size(s: &str) -> Result<usize, String> {
    let t = s.trim();
    let lower = t.to_ascii_lowercase();
    let (num, mult): (&str, usize) = if let Some(p) = lower.strip_suffix("kib") {
        (p, 1024)
    } else if let Some(p) = lower.strip_suffix("mib") {
        (p, 1024 * 1024)
    } else if let Some(p) = lower.strip_suffix("gib") {
        (p, 1024 * 1024 * 1024)
    } else if let Some(p) = lower.strip_suffix("kb") {
        (p, 1000)
    } else if let Some(p) = lower.strip_suffix("mb") {
        (p, 1000 * 1000)
    } else if let Some(p) = lower.strip_suffix('b') {
        (p, 1)
    } else {
        (lower.as_str(), 1)
    };
    let n: usize = num
        .trim()
        .parse()
        .map_err(|_| format!("bad size {:?}", s))?;
    let bytes = n.checked_mul(mult).ok_or("size overflow")?;
    if bytes == 0 || !bytes.is_multiple_of(4) {
        return Err(format!("size {:?} must be a positive multiple of 4 bytes", s));
    }
    Ok(bytes)
}

fn fmt_size(bytes: usize) -> String {
    if bytes.is_multiple_of(1024 * 1024) {
        format!("{}MiB", bytes / (1024 * 1024))
    } else if bytes.is_multiple_of(1024) {
        format!("{}KiB", bytes / 1024)
    } else {
        format!("{}B", bytes)
    }
}

fn parse_usize_list(s: &str) -> Result<Vec<usize>, String> {
    let v: Vec<usize> = s
        .split(',')
        .filter(|x| !x.trim().is_empty())
        .map(|x| x.trim().parse::<usize>().map_err(|_| format!("bad number {:?}", x)))
        .collect::<Result<Vec<_>, _>>()?;
    if v.is_empty() {
        return Err("list must not be empty".into());
    }
    Ok(v)
}

fn percentile(sorted: &[f32], pct: f64) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (((sorted.len() - 1) as f64) * pct / 100.0).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn main() {
    if let Err(e) = run() {
        eprintln!("tp_allreduce_bench: ERROR: {}", e);
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let mut rank: u32 = 0;
    let mut ip: Option<IpAddr> = None;
    let mut peer: Option<IpAddr> = None;
    let mut port: u16 = 18775;
    let mut cubin = PathBuf::from("target/tp_allreduce_sm121a.cubin");
    let mut sizes: Vec<usize> = vec![
        4 * 1024,
        16 * 1024,
        512 * 1024,
        1024 * 1024,
        2 * 1024 * 1024,
        4 * 1024 * 1024,
        8 * 1024 * 1024,
    ];
    let mut iters: usize = 1000;
    let mut mode = "rdma".to_string();
    let mut ib_dev: Option<String> = None;
    let mut gid_index: Option<u32> = None;
    let mut dtype = "bf16".to_string();
    let mut max_bytes_override: Option<usize> = None;
    let mut proxy_cpu: Option<usize> = None;
    let mut proxy_spin_us: Option<usize> = None;
    let mut flag_mode: Option<String> = None;
    let mut single_rail_max: Option<usize> = None;
    let mut pipe_min_kib: Option<usize> = None;
    let mut ring_budget_mib: Option<usize> = None;
    let mut rows_opt: Option<Vec<usize>> = None;
    let mut cols_opt: Option<Vec<usize>> = None;

    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        let a = &args[i];
        let mut next = || -> Result<String, String> {
            i += 1;
            args.get(i)
                .cloned()
                .ok_or_else(|| format!("missing value for {}", a))
        };
        match a.as_str() {
            "--rank" => rank = next()?.parse().map_err(|_| "bad --rank")?,
            "--ip" => ip = Some(next()?.parse().map_err(|_| "bad --ip")?),
            "--peer" => peer = Some(next()?.parse().map_err(|_| "bad --peer")?),
            "--port" => port = next()?.parse().map_err(|_| "bad --port")?,
            "--cubin" => cubin = PathBuf::from(next()?),
            "--sizes" => {
                let s = next()?;
                sizes = s
                    .split(',')
                    .filter(|x| !x.trim().is_empty())
                    .map(parse_size)
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--iters" => iters = next()?.parse().map_err(|_| "bad --iters")?,
            "--mode" => mode = next()?.to_ascii_lowercase(),
            "--dev" | "--ib-dev" => ib_dev = Some(next()?),
            "--gid-index" => gid_index = Some(next()?.parse().map_err(|_| "bad --gid-index")?),
            "--dtype" => dtype = next()?.to_ascii_lowercase(),
            "--max-bytes" => {
                max_bytes_override = Some(parse_size(&next()?)?);
            }
            "--proxy-cpu" => {
                proxy_cpu = Some(next()?.parse().map_err(|_| "bad --proxy-cpu")?);
            }
            "--proxy-spin-us" => {
                proxy_spin_us = Some(next()?.parse().map_err(|_| "bad --proxy-spin-us")?);
            }
            "--flag-mode" => flag_mode = Some(next()?),
            "--single-rail-max" => {
                single_rail_max = Some(parse_size(&next()?)?);
            }
            "--pipe-min-kib" => {
                pipe_min_kib = Some(next()?.parse().map_err(|_| "bad --pipe-min-kib")?);
            }
            "--ring-budget-mib" => {
                ring_budget_mib = Some(next()?.parse().map_err(|_| "bad --ring-budget-mib")?);
            }
            "--rows" => rows_opt = Some(parse_usize_list(&next()?)?),
            "--cols" => cols_opt = Some(parse_usize_list(&next()?)?),
            "--help" | "-h" => {
                println!("tp_allreduce_bench --rank <0|1> --ip <ip> --peer <ip> --port <port> --cubin <file> --sizes 6KiB,12KiB,16KiB,512KiB,1MiB,2MiB,4MiB,8MiB --iters N --mode rdma|tcp|graph|fused|fused_wire_bf16|rmsnorm|fp8_blk32|fp8_blk32_bf16|fp8_blk32_f32_to_bf16|allgather|allgather_rows|inline_tiny|tail_stress [--flag-mode write_flag|tail|imm] [--single-rail-max bytes] [--pipe-min-kib kib] [--ring-budget-mib mib] [--proxy-cpu core] [--proxy-spin-us us (0=infinite spin)] [--rows 1,16,512,2048] [--cols 768,2048] [--dev dev] [--gid-index idx] [--dtype bf16|f32]");
                return Ok(());
            }
            other => return Err(format!("unknown argument {}", other)),
        }
        i += 1;
    }
    if !matches!(
        mode.as_str(),
        "rdma"
            | "tcp"
            | "graph"
            | "fused"
            | "fused_wire_bf16"
            | "rmsnorm"
            | "fp8_blk32"
            | "fp8_blk32_bf16"
            | "fp8_blk32_f32_to_bf16"
            | "allgather"
            | "allgather_rows"
            | "inline_tiny"
            | "tail_stress"
    ) {
        return Err(format!(
            "unknown --mode {} (expected rdma|tcp|graph|fused|fused_wire_bf16|rmsnorm|fp8_blk32|fp8_blk32_bf16|allgather|allgather_rows|inline_tiny|tail_stress)",
            mode
        ));
    }
    if dtype != "bf16" && dtype != "f32" {
        return Err(format!("unknown --dtype {} (expected bf16|f32)", dtype));
    }
    if sizes.is_empty() {
        return Err("--sizes must not be empty".into());
    }
    if let Some(c) = proxy_cpu {
        // SAFETY: single-threaded CLI setup before any threads are spawned.
        unsafe {
            std::env::set_var("PERENCE_TP_PROXY_CPU", c.to_string());
        }
    }
    if let Some(us) = proxy_spin_us {
        // SAFETY: single-threaded CLI setup before any threads are spawned.
        unsafe {
            std::env::set_var("PERENCE_TP_PROXY_SPIN_US", us.to_string());
        }
    }
    if let Some(fm) = flag_mode {
        // SAFETY: single-threaded CLI setup before any threads are spawned.
        unsafe {
            std::env::set_var("PERENCE_TP_RDMA_FLAG_MODE", fm);
        }
    }
    if let Some(sr) = single_rail_max {
        // SAFETY: single-threaded CLI setup before any threads are spawned.
        unsafe {
            std::env::set_var("PERENCE_TP_SINGLE_RAIL_MAX_BYTES", sr.to_string());
        }
    }
    if let Some(pm) = pipe_min_kib {
        // SAFETY: single-threaded CLI setup before any threads are spawned.
        unsafe {
            std::env::set_var("PERENCE_TP_PIPE_MIN_KIB", pm.to_string());
        }
    }
    if let Some(rb) = ring_budget_mib {
        // SAFETY: single-threaded CLI setup before any threads are spawned.
        unsafe {
            std::env::set_var("PERENCE_TP_RING_BUDGET_MIB", rb.to_string());
        }
    }
    let rows_requested = rows_opt.is_some() || cols_opt.is_some();
    let rows_list = rows_opt.unwrap_or_else(|| vec![1, 16, 512, 2048]);
    let cols_list = cols_opt.unwrap_or_else(|| vec![768, 2048]);
    if rows_list.contains(&0) || cols_list.contains(&0) {
        return Err("--rows/--cols values must be > 0".into());
    }
    let max_rows_bytes = rows_list
        .iter()
        .flat_map(|&r| cols_list.iter().map(move |&c| (r, c)))
        .map(|(r, c)| {
            r.checked_mul(c)
                .and_then(|n| n.checked_mul(2))
                .ok_or_else(|| format!("rows {} * cols {} overflow", r, c))
        })
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .max()
        .unwrap_or(0);
    let max_size = *sizes.iter().max().unwrap();
    let use_rows_bytes = mode == "allgather_rows" || (mode == "graph" && rows_requested);
    let base_max = if use_rows_bytes {
        max_size.max(max_rows_bytes)
    } else {
        max_size
    };
    let max_bytes = max_bytes_override.unwrap_or(base_max).max(max_size);
    let is_f32 = dtype == "f32";
    let elem = if is_f32 { 4usize } else { 2usize };

    let transport = match mode.as_str() {
        "tcp" => TpTransport::Tcp,
        _ => TpTransport::Rdma,
    };

    let cuda = Cuda::load_and_init()?;
    let cfg = TpCollectiveConfig {
        rank,
        size: 2,
        bind_ip: ip,
        peer_ip: peer,
        tcp_port: port,
        ib_device: ib_dev,
        gid_index,
        cubin_path: cubin,
        max_bytes,
        transport,
    };
    let coll = TpCollective::connect(cfg).map_err(|e| format!("connect failed: {}", e))?;
    eprintln!(
        "[rank {}] connected via {} flag_mode={} (max_bytes={}, proxy_cpu={:?}, ring_slots={})",
        rank,
        coll.transport_name(),
        coll.flag_mode_name(),
        max_bytes,
        coll.proxy_cpu(),
        coll.ring_slots()
    );

    let stream = cuda.stream()?;
    let data = cuda.alloc(max_bytes)?;
    let src = cuda.alloc(max_bytes)?;
    let dst = cuda.alloc(max_bytes * 2)?;
    let norm_w = cuda.alloc(768 * 4)?;
    let mut host = vec![0u8; max_bytes * 2];
    {
        let mut nw = vec![0u8; 768 * 4];
        fill_f32(&mut nw, 768, 1.0);
        cuda.htod(norm_w, nw.as_ptr() as *const c_void, nw.len())?;
    }

    let res = (|| -> Result<(), String> {
        match mode.as_str() {
            "graph" => {
                run_graph_mode(
                    &cuda, &coll, stream, data, src, dst, norm_w, &mut host, &sizes, iters, rank, false,
                )?;
                let small = *sizes.iter().min().unwrap();
                run_graph_mode(
                    &cuda, &coll, stream, data, src, dst, norm_w, &mut host, &[small], iters, rank, true,
                )?;
                if rows_requested {
                    run_rows_graph_mode(
                        &cuda,
                        &coll,
                        stream,
                        data,
                        src,
                        dst,
                        &mut host,
                        &rows_list,
                        &cols_list,
                        iters,
                        rank,
                    )?;
                }
            }
            "fused" => {
                run_op_mode(
                    &cuda, &coll, stream, data, dst, norm_w, &mut host, &sizes, iters, rank, Op::Fused,
                )?;
            }
            "fused_wire_bf16" => {
                run_op_mode(
                    &cuda, &coll, stream, data, dst, norm_w, &mut host, &sizes, iters, rank, Op::FusedWireBf16,
                )?;
            }
            "rmsnorm" => {
                run_op_mode(
                    &cuda, &coll, stream, data, dst, norm_w, &mut host, &sizes, iters, rank, Op::Rmsnorm,
                )?;
            }
            "fp8_blk32" => {
                run_op_mode(
                    &cuda, &coll, stream, data, dst, norm_w, &mut host, &sizes, iters, rank, Op::Fp8Blk32,
                )?;
            }
            "fp8_blk32_bf16" => {
                run_op_mode(
                    &cuda,
                    &coll,
                    stream,
                    data,
                    dst,
                    norm_w,
                    &mut host,
                    &sizes,
                    iters,
                    rank,
                    Op::Fp8Blk32Bf16,
                )?;
            }
            "fp8_blk32_f32_to_bf16" => {
                run_op_mode(
                    &cuda,
                    &coll,
                    stream,
                    data,
                    dst,
                    norm_w,
                    &mut host,
                    &sizes,
                    iters,
                    rank,
                    Op::Fp8Blk32F32ToBf16,
                )?;
            }
            "tail_stress" => {
                run_tail_stress_mode(&cuda, &coll, stream, data, dst, &mut host, &sizes, iters, rank)?;
            }
            "allgather" => {
                run_op_mode(
                    &cuda, &coll, stream, data, dst, norm_w, &mut host, &sizes, iters, rank, Op::Allgather,
                )?;
            }
            "inline_tiny" => {
                run_op_mode(
                    &cuda, &coll, stream, data, dst, norm_w, &mut host, &sizes, iters, rank, Op::InlineTiny,
                )?;
            }
            "allgather_rows" => {
                run_rows_mode(
                    &cuda,
                    &coll,
                    stream,
                    data,
                    dst,
                    &mut host,
                    &rows_list,
                    &cols_list,
                    iters,
                    rank,
                )?;
            }
            _ => run_latency_mode(
                &cuda, &coll, stream, data, &mut host, &sizes, iters, rank, is_f32, elem,
            )?,
        }
        Ok(())
    })();

    cuda.synchronize(stream).ok();
    cuda.destroy_stream(stream);
    cuda.free(data);
    cuda.free(src);
    cuda.free(dst);
    cuda.free(norm_w);
    let stats = coll.stats();
    eprintln!(
        "[rank {}] stats: allreduces={} allgathers={} bytes={} max_enqueue_us={:.2} transport={}",
        rank,
        stats.allreduces,
        stats.allgathers,
        stats.bytes,
        stats.max_enqueue_us,
        stats.transport
    );
    res?;
    println!("ALLREDUCE_BENCH_OK");
    Ok(())
}

fn fill_bf16(buf: &mut [u8], elems: usize, bits: u16) {
    for i in 0..elems {
        let b = bits.to_le_bytes();
        buf[2 * i] = b[0];
        buf[2 * i + 1] = b[1];
    }
}

fn fill_f32(buf: &mut [u8], elems: usize, val: f32) {
    let b = val.to_le_bytes();
    for i in 0..elems {
        buf[4 * i..4 * i + 4].copy_from_slice(&b);
    }
}

fn dtype_name(is_f32: bool) -> &'static str {
    if is_f32 { "f32" } else { "bf16" }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Op {
    AllreduceBf16,
    AllreduceF32,
    Fused,
    FusedWireBf16,
    Rmsnorm,
    Fp8Blk32,
    Fp8Blk32Bf16,
    Fp8Blk32F32ToBf16,
    Allgather,
    InlineTiny,
}

impl Op {
    fn label(self) -> &'static str {
        match self {
            Op::AllreduceBf16 => "allreduce_bf16",
            Op::AllreduceF32 => "allreduce_f32",
            Op::Fused => "fused_f32_to_bf16",
            Op::FusedWireBf16 => "fused_f32_wire_bf16",
            Op::Rmsnorm => "rmsnorm_bf16",
            Op::Fp8Blk32 => "fp8_blk32",
            Op::Fp8Blk32Bf16 => "fp8_blk32_bf16",
            Op::Fp8Blk32F32ToBf16 => "fp8_blk32_f32_to_bf16",
            Op::Allgather => "allgather_bf16",
            Op::InlineTiny => "allgather_inline_bytes",
        }
    }
    fn out_bytes(self, size: usize) -> usize {
        match self {
            Op::Fused | Op::FusedWireBf16 | Op::Fp8Blk32F32ToBf16 => size / 2,
            Op::Allgather | Op::InlineTiny => size * 2,
            Op::Rmsnorm => (size / (768 * 2)).max(1) * 768 * 2,
            Op::Fp8Blk32 | Op::Fp8Blk32Bf16 | Op::AllreduceBf16 | Op::AllreduceF32 => size,
        }
    }
}

fn enqueue_op(
    op: Op,
    coll: &TpCollective,
    stream: *mut c_void,
    data: u64,
    dst: u64,
    norm_w: u64,
    size: usize,
) -> Result<(), String> {
    unsafe {
        match op {
            Op::AllreduceBf16 => coll.allreduce_sum_bf16(data, size / 2, stream),
            Op::AllreduceF32 => coll.allreduce_sum_f32(data, size / 4, stream),
            Op::Fused => coll.allreduce_sum_f32_to_bf16(dst, data, size / 4, stream),
            Op::FusedWireBf16 => {
                coll.allreduce_sum_f32_to_bf16_wire_bf16(dst, data, size / 4, stream)
            }
            Op::Rmsnorm => {
                let rows = (size / (768 * 2)).max(1);
                coll.allreduce_sum_bf16_rmsnorm_bf16(
                    dst,
                    data,
                    norm_w,
                    RmsnormShape::new(rows, 768, 1e-6),
                    stream,
                )
            }
            Op::Fp8Blk32 => coll.allreduce_sum_f32_wire_fp8_blk32(dst, data, size / 4, stream),
            Op::Fp8Blk32Bf16 => coll.allreduce_sum_bf16_wire_fp8_blk32(dst, data, size / 2, stream),
            Op::Fp8Blk32F32ToBf16 => {
                coll.allreduce_sum_f32_to_bf16_wire_fp8_blk32(dst, data, size / 4, stream)
            }
            Op::Allgather => coll.allgather_bf16(dst, data, size / 2, stream),
            Op::InlineTiny => coll.allgather_inline_bytes(dst, data, size, stream),
        }
    }
    .map_err(|e| format!("{} failed: {}", op.label(), e))
}

fn inline_pattern(rank: u32, idx: usize) -> u8 {
    (((rank + 1) as u8).wrapping_mul(0x31)) ^ (idx.wrapping_mul(17) as u8)
}

fn check_op_result(
    op: Op,
    host: &[u8],
    size: usize,
    rank: u32,
) -> Result<(), String> {
    let bad = match op {
        Op::AllreduceBf16 => {
            let elems = size / 2;
            (0..elems)
                .filter(|&i| {
                    u16::from_le_bytes(host[2 * i..2 * i + 2].try_into().unwrap()) != 0
                })
                .count()
        }
        Op::AllreduceF32 => {
            let elems = size / 4;
            (0..elems)
                .filter(|&i| {
                    f32::from_le_bytes(host[4 * i..4 * i + 4].try_into().unwrap()) != 0.0
                })
                .count()
        }
        Op::Fused | Op::FusedWireBf16 => {
            let elems = size / 4;
            (0..elems)
                .filter(|&i| {
                    u16::from_le_bytes(host[2 * i..2 * i + 2].try_into().unwrap()) != 0x4040
                })
                .count()
        }
        Op::Rmsnorm => {
            let elems = (size / (768 * 2)).max(1) * 768;
            (0..elems)
                .filter(|&i| {
                    u16::from_le_bytes(host[2 * i..2 * i + 2].try_into().unwrap()) != 0x3f80
                })
                .count()
        }
        Op::Fp8Blk32 => {
            let elems = size / 4;
            (0..elems)
                .filter(|&i| {
                    let v = f32::from_le_bytes(host[4 * i..4 * i + 4].try_into().unwrap());
                    !v.is_finite() || (v - 3.0).abs() > 0.02
                })
                .count()
        }
        Op::Fp8Blk32Bf16 => {
            let elems = size / 2;
            (0..elems)
                .filter(|&i| {
                    let b = u16::from_le_bytes(host[2 * i..2 * i + 2].try_into().unwrap());
                    let v = f32::from_bits((b as u32) << 16);
                    !v.is_finite() || (v - 3.0).abs() > 0.02
                })
                .count()
        }
        Op::Fp8Blk32F32ToBf16 => {
            let elems = size / 4;
            (0..elems)
                .filter(|&i| {
                    let b = u16::from_le_bytes(host[2 * i..2 * i + 2].try_into().unwrap());
                    let v = f32::from_bits((b as u32) << 16);
                    !v.is_finite() || (v - 3.0).abs() > 0.02
                })
                .count()
        }
        Op::Allgather => {
            let elems = size / 2;
            let mut bad = 0usize;
            for i in 0..elems {
                let v = u16::from_le_bytes(host[2 * i..2 * i + 2].try_into().unwrap());
                if v != 0x3f80 {
                    bad += 1;
                }
            }
            for i in 0..elems {
                let off = size + 2 * i;
                let v = u16::from_le_bytes(host[off..off + 2].try_into().unwrap());
                if v != 0x4000 {
                    bad += 1;
                }
            }
            let _ = rank;
            bad
        }
        Op::InlineTiny => {
            let mut bad = 0usize;
            for i in 0..size {
                if host[i] != inline_pattern(0, i) {
                    bad += 1;
                }
                if host[size + i] != inline_pattern(1, i) {
                    bad += 1;
                }
            }
            bad
        }
    };
    if bad != 0 {
        return Err(format!(
            "{} correctness failed for {}: {} elements wrong",
            op.label(),
            fmt_size(size),
            bad
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_latency_mode(
    cuda: &Cuda,
    coll: &TpCollective,
    stream: *mut c_void,
    data: u64,
    host: &mut [u8],
    sizes: &[usize],
    iters: usize,
    rank: u32,
    is_f32: bool,
    elem: usize,
) -> Result<(), String> {
    // Rank0 uses +1.0, rank1 uses -1.0 so every in-place all-reduce yields 0.0
    // and repeated in-place iterations cannot overflow.
    for &size in sizes {
        let elems = size / elem;
        if is_f32 {
            fill_f32(&mut host[..size], elems, if rank == 0 { 1.0 } else { -1.0 });
        } else {
            fill_bf16(&mut host[..size], elems, if rank == 0 { 0x3f80 } else { 0xbf80 });
        }
        cuda.htod(data, host.as_ptr() as *const c_void, size)?;
        cuda.synchronize(stream)?;

        for _ in 0..32 {
            unsafe {
                if is_f32 {
                    coll.allreduce_sum_f32(data, elems, stream)
                } else {
                    coll.allreduce_sum_bf16(data, elems, stream)
                }
            }
            .map_err(|e| format!("warmup allreduce failed: {}", e))?;
        }
        cuda.synchronize(stream)?;

        let mut starts = Vec::with_capacity(iters);
        let mut ends = Vec::with_capacity(iters);
        for _ in 0..iters {
            let mut s: *mut c_void = ptr::null_mut();
            let mut e: *mut c_void = ptr::null_mut();
            ck("cuEventCreate", unsafe { (cuda.event_create)(&mut s, 0) })?;
            ck("cuEventCreate", unsafe { (cuda.event_create)(&mut e, 0) })?;
            starts.push(s);
            ends.push(e);
        }
        for idx in 0..iters {
            ck(
                "cuEventRecord",
                unsafe { (cuda.event_record)(starts[idx], stream) },
            )?;
            unsafe {
                if is_f32 {
                    coll.allreduce_sum_f32(data, elems, stream)
                } else {
                    coll.allreduce_sum_bf16(data, elems, stream)
                }
            }
            .map_err(|e| format!("allreduce failed: {}", e))?;
            ck(
                "cuEventRecord",
                unsafe { (cuda.event_record)(ends[idx], stream) },
            )?;
        }
        cuda.synchronize(stream)?;
        let mut samples = Vec::with_capacity(iters);
        for idx in 0..iters {
            let mut ms: f32 = 0.0;
            ck(
                "cuEventElapsedTime",
                unsafe { (cuda.event_elapsed)(&mut ms, starts[idx], ends[idx]) },
            )?;
            samples.push(ms * 1000.0);
        }
        let mut total_ms: f32 = 0.0;
        ck(
            "cuEventElapsedTime",
            unsafe { (cuda.event_elapsed)(&mut total_ms, starts[0], ends[iters - 1]) },
        )?;
        for ev in starts.into_iter().chain(ends) {
            let _ = unsafe { (cuda.event_destroy)(ev) };
        }
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p50 = percentile(&samples, 50.0);
        let p99 = percentile(&samples, 99.0);
        let min = samples[0];
        let max = samples[samples.len() - 1];
        let avg = (total_ms * 1000.0) / (iters as f32);

        cuda.dtoh(host.as_mut_ptr() as *mut c_void, data, size)?;
        ck("cuStreamSynchronize", unsafe { (cuda.stream_sync)(stream) })?;
        let mut bad = 0usize;
        if is_f32 {
            for i in 0..elems {
                let v = f32::from_le_bytes(host[4 * i..4 * i + 4].try_into().unwrap());
                if v != 0.0 {
                    bad += 1;
                }
            }
        } else {
            for i in 0..elems {
                let v = u16::from_le_bytes(host[2 * i..2 * i + 2].try_into().unwrap());
                if v != 0 {
                    bad += 1;
                }
            }
        }
        if bad != 0 {
            return Err(format!(
                "correctness failed for {}: {} elements not zero",
                fmt_size(size),
                bad
            ));
        }
        let gbps = (size as f64) / (avg as f64 * 1e3);
        println!(
            "[{}] {} ({} B, {}): avg {:.2} us ({:.2} GB/s), p50 {:.2} us, p99 {:.2} us, min {:.2} us, max {:.2} us (iters {})",
            coll.transport_name(),
            fmt_size(size),
            size,
            dtype_name(is_f32),
            avg,
            gbps,
            p50,
            p99,
            min,
            max,
            iters
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn bench_op_once(
    cuda: &Cuda,
    coll: &TpCollective,
    stream: *mut c_void,
    data: u64,
    dst: u64,
    norm_w: u64,
    host: &mut [u8],
    op: Op,
    size: usize,
    iters: usize,
    rank: u32,
    out_prefix: &str,
) -> Result<(), String> {
    // Non-destructive ops (fused/allgather) can be repeated from a constant
    // source; expected results are exact integers in bf16.
    match op {
        Op::AllreduceBf16 | Op::AllreduceF32 => {
            // Caller uses run_latency_mode for allreduce.
            return Err("internal: bench_op_once does not handle in-place allreduce".into());
        }
        Op::Fused | Op::FusedWireBf16 | Op::Fp8Blk32 | Op::Fp8Blk32F32ToBf16 => {
            let elems = size / 4;
            fill_f32(&mut host[..size], elems, if rank == 0 { 1.0 } else { 2.0 });
        }
        Op::Rmsnorm | Op::Allgather | Op::Fp8Blk32Bf16 => {
            let elems = if op == Op::Rmsnorm {
                (size / (768 * 2)).max(1) * 768
            } else {
                size / 2
            };
            fill_bf16(&mut host[..elems * 2], elems, if rank == 0 { 0x3f80 } else { 0x4000 });
        }
        Op::InlineTiny => {
            for (i, b) in host[..size].iter_mut().enumerate() {
                *b = inline_pattern(rank, i);
            }
        }
    }
    let in_bytes = if op == Op::Rmsnorm {
        (size / (768 * 2)).max(1) * 768 * 2
    } else {
        size
    };
    cuda.htod(data, host.as_ptr() as *const c_void, in_bytes)?;
    cuda.synchronize(stream)?;

    for _ in 0..32 {
        enqueue_op(op, coll, stream, data, dst, norm_w, size)?;
    }
    cuda.synchronize(stream)?;

    let mut starts = Vec::with_capacity(iters);
    let mut ends = Vec::with_capacity(iters);
    for _ in 0..iters {
        let mut s: *mut c_void = ptr::null_mut();
        let mut e: *mut c_void = ptr::null_mut();
        ck("cuEventCreate", unsafe { (cuda.event_create)(&mut s, 0) })?;
        ck("cuEventCreate", unsafe { (cuda.event_create)(&mut e, 0) })?;
        starts.push(s);
        ends.push(e);
    }
    for idx in 0..iters {
        ck(
            "cuEventRecord",
            unsafe { (cuda.event_record)(starts[idx], stream) },
        )?;
        enqueue_op(op, coll, stream, data, dst, norm_w, size)?;
        ck(
            "cuEventRecord",
            unsafe { (cuda.event_record)(ends[idx], stream) },
        )?;
    }
    cuda.synchronize(stream)?;
    let mut samples = Vec::with_capacity(iters);
    for idx in 0..iters {
        let mut ms: f32 = 0.0;
        ck(
            "cuEventElapsedTime",
            unsafe { (cuda.event_elapsed)(&mut ms, starts[idx], ends[idx]) },
        )?;
        samples.push(ms * 1000.0);
    }
    let mut total_ms: f32 = 0.0;
    ck(
        "cuEventElapsedTime",
        unsafe { (cuda.event_elapsed)(&mut total_ms, starts[0], ends[iters - 1]) },
    )?;
    for ev in starts.into_iter().chain(ends) {
        let _ = unsafe { (cuda.event_destroy)(ev) };
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p50 = percentile(&samples, 50.0);
    let p99 = percentile(&samples, 99.0);
    let min = samples[0];
    let max = samples[samples.len() - 1];
    let avg = (total_ms * 1000.0) / (iters as f32);

    let out_bytes = op.out_bytes(size);
    cuda.dtoh(host.as_mut_ptr() as *mut c_void, dst, out_bytes)?;
    ck("cuStreamSynchronize", unsafe { (cuda.stream_sync)(stream) })?;
    check_op_result(op, host, size, rank)?;
    let gbps = (in_bytes as f64) / (avg as f64 * 1e3);
    println!(
        "[{}] {} ({} B, {}): avg {:.2} us ({:.2} GB/s), p50 {:.2} us, p99 {:.2} us, min {:.2} us, max {:.2} us (iters {})",
        out_prefix,
        fmt_size(in_bytes),
        in_bytes,
        op.label(),
        avg,
        gbps,
        p50,
        p99,
        min,
        max,
        iters
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_op_mode(
    cuda: &Cuda,
    coll: &TpCollective,
    stream: *mut c_void,
    data: u64,
    dst: u64,
    norm_w: u64,
    host: &mut [u8],
    sizes: &[usize],
    iters: usize,
    rank: u32,
    op: Op,
) -> Result<(), String> {
    let prefix = match op {
        Op::Fused => "fused",
        Op::FusedWireBf16 => "fused_wire_bf16",
        Op::Rmsnorm => "rmsnorm",
        Op::Fp8Blk32 => "fp8_blk32",
        Op::Fp8Blk32Bf16 => "fp8_blk32_bf16",
        Op::Fp8Blk32F32ToBf16 => "fp8_blk32_f32_to_bf16",
        Op::Allgather => "allgather",
        Op::InlineTiny => "inline_tiny",
        _ => "op",
    };
    for &size in sizes {
        bench_op_once(
            cuda, coll, stream, data, dst, norm_w, host, op, size, iters, rank, prefix,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_graph_mode(
    cuda: &Cuda,
    coll: &TpCollective,
    stream: *mut c_void,
    data: u64,
    src: u64,
    dst: u64,
    norm_w: u64,
    host: &mut [u8],
    sizes: &[usize],
    iters: usize,
    rank: u32,
    is_f32: bool,
) -> Result<(), String> {
    for &size in sizes {
        let op = if is_f32 {
            Op::AllreduceF32
        } else {
            Op::AllreduceBf16
        };
        graph_check_op(cuda, coll, stream, data, src, dst, norm_w, host, &[size], iters, rank, op)?;
    }
    if !is_f32 {
        // Fused, bf16-wire, rmsnorm, and all-gather graph replay checks.
        for &size in sizes {
            for &op in &[Op::Fused, Op::FusedWireBf16, Op::Allgather] {
                graph_check_op(
                    cuda,
                    coll,
                    stream,
                    data,
                    src,
                    dst,
                    norm_w,
                    host,
                    &[size],
                    iters,
                    rank,
                    op,
                )?;
            }
            if size >= 768 * 2 {
                graph_check_op(
                    cuda,
                    coll,
                    stream,
                    data,
                    src,
                    dst,
                    norm_w,
                    host,
                    &[size],
                    iters,
                    rank,
                    Op::Rmsnorm,
                )?;
            }
            if size <= 1024 {
                graph_check_op(
                    cuda,
                    coll,
                    stream,
                    data,
                    src,
                    dst,
                    norm_w,
                    host,
                    &[size],
                    iters,
                    rank,
                    Op::InlineTiny,
                )?;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn graph_check_op(
    cuda: &Cuda,
    coll: &TpCollective,
    stream: *mut c_void,
    data: u64,
    src: u64,
    dst: u64,
    norm_w: u64,
    host: &mut [u8],
    sizes: &[usize],
    iters: usize,
    rank: u32,
    op: Op,
) -> Result<(), String> {
    for &size in sizes {
        // Contract: rank0=1.0, rank1=2.0 => sum is 3.0; allgather slices are
        // rank0=1.0 then rank1=2.0.
        let in_bytes = if op == Op::Rmsnorm {
            (size / (768 * 2)).max(1) * 768 * 2
        } else {
            size
        };
        match op {
            Op::AllreduceF32 | Op::Fused | Op::FusedWireBf16 | Op::Fp8Blk32 | Op::Fp8Blk32F32ToBf16 => {
                fill_f32(&mut host[..in_bytes], in_bytes / 4, if rank == 0 { 1.0 } else { 2.0 });
            }
            Op::AllreduceBf16 | Op::Allgather | Op::Rmsnorm | Op::Fp8Blk32Bf16 => {
                fill_bf16(&mut host[..in_bytes], in_bytes / 2, if rank == 0 { 0x3f80 } else { 0x4000 });
            }
            Op::InlineTiny => {
                for (i, b) in host[..in_bytes].iter_mut().enumerate() {
                    *b = inline_pattern(rank, i);
                }
            }
        }
        cuda.htod(src, host.as_ptr() as *const c_void, in_bytes)?;
        cuda.htod(data, host.as_ptr() as *const c_void, in_bytes)?;
        cuda.synchronize(stream)?;

        // Warmup one non-graph collective to activate the proxy threads.
        enqueue_op(op, coll, stream, data, dst, norm_w, size)?;
        cuda.synchronize(stream)?;

        ck(
            "cuStreamBeginCapture",
            unsafe { (cuda.stream_begin_capture)(stream, 1) },
        )?;
        let cap_res = (|| -> Result<(), String> {
            ck(
                "cuMemcpyDtoDAsync",
                unsafe { (cuda.memcpy_dtod_async)(data, src, in_bytes, stream) },
            )?;
            enqueue_op(op, coll, stream, data, dst, norm_w, size)?;
            Ok(())
        })();
        let mut graph: *mut c_void = ptr::null_mut();
        let end_rc = unsafe { (cuda.stream_end_capture)(stream, &mut graph) };
        if let Err(e) = cap_res {
            let _ = unsafe { (cuda.graph_destroy)(graph) };
            return Err(e);
        }
        ck("cuStreamEndCapture", end_rc)?;
        let mut gexec: *mut c_void = ptr::null_mut();
        let inst = unsafe { (cuda.graph_instantiate)(&mut gexec, graph, 0) };
        if inst != 0 {
            let _ = unsafe { (cuda.graph_destroy)(graph) };
            return Err(format!("cuGraphInstantiateWithFlags failed: {}", inst));
        }
        let _ = unsafe { (cuda.graph_destroy)(graph) };

        let mut starts = Vec::with_capacity(iters);
        let mut ends = Vec::with_capacity(iters);
        for _ in 0..iters {
            let mut s: *mut c_void = ptr::null_mut();
            let mut e: *mut c_void = ptr::null_mut();
            ck("cuEventCreate", unsafe { (cuda.event_create)(&mut s, 0) })?;
            ck("cuEventCreate", unsafe { (cuda.event_create)(&mut e, 0) })?;
            starts.push(s);
            ends.push(e);
        }
        for idx in 0..iters {
            ck(
                "cuEventRecord",
                unsafe { (cuda.event_record)(starts[idx], stream) },
            )?;
            ck(
                "cuGraphLaunch",
                unsafe { (cuda.graph_launch)(gexec, stream) },
            )?;
            ck(
                "cuEventRecord",
                unsafe { (cuda.event_record)(ends[idx], stream) },
            )?;
        }
        cuda.synchronize(stream)?;
        let mut samples = Vec::with_capacity(iters);
        for idx in 0..iters {
            let mut ms: f32 = 0.0;
            ck(
                "cuEventElapsedTime",
                unsafe { (cuda.event_elapsed)(&mut ms, starts[idx], ends[idx]) },
            )?;
            samples.push(ms * 1000.0);
        }
        for ev in starts.into_iter().chain(ends) {
            let _ = unsafe { (cuda.event_destroy)(ev) };
        }
        let _ = unsafe { (cuda.graph_exec_destroy)(gexec) };

        samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p50 = percentile(&samples, 50.0);
        let p99 = percentile(&samples, 99.0);

        // Verify results.
        let out_ptr = match op {
            Op::AllreduceBf16 | Op::AllreduceF32 => data,
            Op::Fused | Op::FusedWireBf16 | Op::Rmsnorm | Op::Fp8Blk32 | Op::Fp8Blk32Bf16 | Op::Fp8Blk32F32ToBf16 | Op::Allgather | Op::InlineTiny => dst,
        };
        let out_bytes = op.out_bytes(size);
        cuda.dtoh(host.as_mut_ptr() as *mut c_void, out_ptr, out_bytes)?;
        ck("cuStreamSynchronize", unsafe { (cuda.stream_sync)(stream) })?;
        let bad = match op {
            Op::AllreduceF32 => {
                (0..size / 4)
                    .filter(|&i| {
                        f32::from_le_bytes(host[4 * i..4 * i + 4].try_into().unwrap()) != 3.0
                    })
                    .count()
            }
            Op::AllreduceBf16 => {
                let elems = size / 2;
                (0..elems)
                    .filter(|&i| {
                        u16::from_le_bytes(host[2 * i..2 * i + 2].try_into().unwrap()) != 0x4040
                    })
                    .count()
            }
            Op::Fused | Op::FusedWireBf16 => {
                let elems = size / 4;
                (0..elems)
                    .filter(|&i| {
                        u16::from_le_bytes(host[2 * i..2 * i + 2].try_into().unwrap()) != 0x4040
                    })
                    .count()
            }
            Op::Rmsnorm | Op::Fp8Blk32 | Op::Fp8Blk32Bf16 | Op::Fp8Blk32F32ToBf16 | Op::Allgather | Op::InlineTiny => {
                if check_op_result(op, host, size, rank).is_err() { 1 } else { 0 }
            }
        };
        if bad != 0 {
            return Err(format!(
                "graph replay {} correctness failed for {}: {} elements wrong",
                op.label(),
                fmt_size(size),
                bad
            ));
        }
        println!(
            "[graph] {} ({} B, {}): p50 {:.2} us, p99 {:.2} us (replays {}, correctness OK)",
            fmt_size(size),
            size,
            op.label(),
            p50,
            p99,
            iters
        );
    }
    Ok(())
}

fn bf16_row_bits(rank: u32, row: usize, col: usize) -> u16 {
    let h = if rank == 0 {
        row.wrapping_mul(37).wrapping_add(col.wrapping_mul(11)) & 0x7f
    } else {
        (row.wrapping_mul(53).wrapping_add(col.wrapping_mul(7)) ^ 0x55) & 0x7f
    };
    0x3f80u16 | h as u16
}

fn fill_rows_src(host: &mut [u8], rows: usize, cols: usize, rank: u32) {
    let bytes = rows * cols * 2;
    for r in 0..rows {
        for c in 0..cols {
            let bits = bf16_row_bits(rank, r, c).to_le_bytes();
            let off = (r * cols + c) * 2;
            host[off] = bits[0];
            host[off + 1] = bits[1];
        }
    }
    debug_assert!(bytes <= host.len());
}

fn check_rows_dst(host: &[u8], rows: usize, cols: usize) -> Result<(), String> {
    let mut bad = 0usize;
    let mut first: Option<(usize, usize, u16, u16)> = None;
    for r in 0..rows {
        let row_base = r * 2 * cols;
        for c in 0..cols {
            let off0 = (row_base + c) * 2;
            let off1 = (row_base + cols + c) * 2;
            let v0 = u16::from_le_bytes([host[off0], host[off0 + 1]]);
            let v1 = u16::from_le_bytes([host[off1], host[off1 + 1]]);
            let e0 = bf16_row_bits(0, r, c);
            let e1 = bf16_row_bits(1, r, c);
            if v0 != e0 || v1 != e1 {
                bad += 1;
                if first.is_none() {
                    first = Some((r, c, if v0 != e0 { v0 } else { v1 }, if v0 != e0 { e0 } else { e1 }));
                }
            }
        }
    }
    if bad != 0 {
        return Err(format!(
            "allgather_rows correctness failed: {} elements wrong, first at row {} col {} got {:#06x} want {:#06x}",
            bad, first.unwrap().0, first.unwrap().1, first.unwrap().2, first.unwrap().3
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn bench_rows_once(
    cuda: &Cuda,
    coll: &TpCollective,
    stream: *mut c_void,
    data: u64,
    dst: u64,
    host: &mut [u8],
    rows: usize,
    cols: usize,
    iters: usize,
    rank: u32,
) -> Result<(), String> {
    let bytes = rows * cols * 2;
    let out_bytes = bytes * 2;
    fill_rows_src(&mut host[..bytes], rows, cols, rank);
    cuda.htod(data, host.as_ptr() as *const c_void, bytes)?;
    cuda.synchronize(stream)?;

    for _ in 0..32 {
        unsafe { coll.allgather_bf16_rows(dst, data, rows, cols, stream) }
            .map_err(|e| format!("allgather_rows warmup failed: {}", e))?;
    }
    cuda.synchronize(stream)?;

    let mut starts = Vec::with_capacity(iters);
    let mut ends = Vec::with_capacity(iters);
    for _ in 0..iters {
        let mut s: *mut c_void = ptr::null_mut();
        let mut e: *mut c_void = ptr::null_mut();
        ck("cuEventCreate", unsafe { (cuda.event_create)(&mut s, 0) })?;
        ck("cuEventCreate", unsafe { (cuda.event_create)(&mut e, 0) })?;
        starts.push(s);
        ends.push(e);
    }
    for idx in 0..iters {
        ck(
            "cuEventRecord",
            unsafe { (cuda.event_record)(starts[idx], stream) },
        )?;
        unsafe { coll.allgather_bf16_rows(dst, data, rows, cols, stream) }
            .map_err(|e| format!("allgather_rows failed: {}", e))?;
        ck(
            "cuEventRecord",
            unsafe { (cuda.event_record)(ends[idx], stream) },
        )?;
    }
    cuda.synchronize(stream)?;
    let mut samples = Vec::with_capacity(iters);
    for idx in 0..iters {
        let mut ms: f32 = 0.0;
        ck(
            "cuEventElapsedTime",
            unsafe { (cuda.event_elapsed)(&mut ms, starts[idx], ends[idx]) },
        )?;
        samples.push(ms * 1000.0);
    }
    for ev in starts.into_iter().chain(ends) {
        let _ = unsafe { (cuda.event_destroy)(ev) };
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p50 = percentile(&samples, 50.0);
    let p99 = percentile(&samples, 99.0);
    let min = samples[0];
    let max = samples[samples.len() - 1];

    cuda.dtoh(host.as_mut_ptr() as *mut c_void, dst, out_bytes)?;
    ck("cuStreamSynchronize", unsafe { (cuda.stream_sync)(stream) })?;
    check_rows_dst(&host[..out_bytes], rows, cols)?;
    println!(
        "[allgather_rows] rows={} cols={} (local {} B, dst {} B): p50 {:.2} us, p99 {:.2} us, min {:.2} us, max {:.2} us (iters {})",
        rows, cols, bytes, out_bytes, p50, p99, min, max, iters
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_rows_mode(
    cuda: &Cuda,
    coll: &TpCollective,
    stream: *mut c_void,
    data: u64,
    dst: u64,
    host: &mut [u8],
    rows_list: &[usize],
    cols_list: &[usize],
    iters: usize,
    rank: u32,
) -> Result<(), String> {
    for &rows in rows_list {
        for &cols in cols_list {
            bench_rows_once(cuda, coll, stream, data, dst, host, rows, cols, iters, rank)?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn graph_check_rows(
    cuda: &Cuda,
    coll: &TpCollective,
    stream: *mut c_void,
    data: u64,
    src: u64,
    dst: u64,
    host: &mut [u8],
    rows: usize,
    cols: usize,
    iters: usize,
    rank: u32,
) -> Result<(), String> {
    let bytes = rows * cols * 2;
    let out_bytes = bytes * 2;
    fill_rows_src(&mut host[..bytes], rows, cols, rank);
    cuda.htod(src, host.as_ptr() as *const c_void, bytes)?;
    cuda.htod(data, host.as_ptr() as *const c_void, bytes)?;
    cuda.synchronize(stream)?;

    unsafe { coll.allgather_bf16_rows(dst, data, rows, cols, stream) }
        .map_err(|e| format!("allgather_rows graph warmup failed: {}", e))?;
    cuda.synchronize(stream)?;

    ck(
        "cuStreamBeginCapture",
        unsafe { (cuda.stream_begin_capture)(stream, 1) },
    )?;
    let cap_res = (|| -> Result<(), String> {
        ck(
            "cuMemcpyDtoDAsync",
            unsafe { (cuda.memcpy_dtod_async)(data, src, bytes, stream) },
        )?;
        unsafe { coll.allgather_bf16_rows(dst, data, rows, cols, stream) }
            .map_err(|e| format!("allgather_rows capture failed: {}", e))?;
        Ok(())
    })();
    let mut graph: *mut c_void = ptr::null_mut();
    let end_rc = unsafe { (cuda.stream_end_capture)(stream, &mut graph) };
    if let Err(e) = cap_res {
        let _ = unsafe { (cuda.graph_destroy)(graph) };
        return Err(e);
    }
    ck("cuStreamEndCapture", end_rc)?;
    let mut gexec: *mut c_void = ptr::null_mut();
    let inst = unsafe { (cuda.graph_instantiate)(&mut gexec, graph, 0) };
    if inst != 0 {
        let _ = unsafe { (cuda.graph_destroy)(graph) };
        return Err(format!("cuGraphInstantiateWithFlags failed: {}", inst));
    }
    let _ = unsafe { (cuda.graph_destroy)(graph) };

    let mut starts = Vec::with_capacity(iters);
    let mut ends = Vec::with_capacity(iters);
    for _ in 0..iters {
        let mut s: *mut c_void = ptr::null_mut();
        let mut e: *mut c_void = ptr::null_mut();
        ck("cuEventCreate", unsafe { (cuda.event_create)(&mut s, 0) })?;
        ck("cuEventCreate", unsafe { (cuda.event_create)(&mut e, 0) })?;
        starts.push(s);
        ends.push(e);
    }
    for idx in 0..iters {
        ck(
            "cuEventRecord",
            unsafe { (cuda.event_record)(starts[idx], stream) },
        )?;
        ck(
            "cuGraphLaunch",
            unsafe { (cuda.graph_launch)(gexec, stream) },
        )?;
        ck(
            "cuEventRecord",
            unsafe { (cuda.event_record)(ends[idx], stream) },
        )?;
    }
    cuda.synchronize(stream)?;
    let mut samples = Vec::with_capacity(iters);
    for idx in 0..iters {
        let mut ms: f32 = 0.0;
        ck(
            "cuEventElapsedTime",
            unsafe { (cuda.event_elapsed)(&mut ms, starts[idx], ends[idx]) },
        )?;
        samples.push(ms * 1000.0);
    }
    for ev in starts.into_iter().chain(ends) {
        let _ = unsafe { (cuda.event_destroy)(ev) };
    }
    let _ = unsafe { (cuda.graph_exec_destroy)(gexec) };
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p50 = percentile(&samples, 50.0);
    let p99 = percentile(&samples, 99.0);

    cuda.dtoh(host.as_mut_ptr() as *mut c_void, dst, out_bytes)?;
    ck("cuStreamSynchronize", unsafe { (cuda.stream_sync)(stream) })?;
    check_rows_dst(&host[..out_bytes], rows, cols)?;
    println!(
        "[graph] rows={} cols={} (allgather_bf16_rows local {} B, dst {} B): p50 {:.2} us, p99 {:.2} us (replays {}, correctness OK)",
        rows, cols, bytes, out_bytes, p50, p99, iters
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_rows_graph_mode(
    cuda: &Cuda,
    coll: &TpCollective,
    stream: *mut c_void,
    data: u64,
    src: u64,
    dst: u64,
    host: &mut [u8],
    rows_list: &[usize],
    cols_list: &[usize],
    iters: usize,
    rank: u32,
) -> Result<(), String> {
    for &rows in rows_list {
        for &cols in cols_list {
            graph_check_rows(cuda, coll, stream, data, src, dst, host, rows, cols, iters, rank)?;
        }
    }
    Ok(())
}

fn tail_stress_byte(rank: u32, iter: usize, idx: usize) -> u8 {
    let mix = (rank as u64).wrapping_mul(0x9E37_79B9)
        ^ (iter as u64).wrapping_mul(0x85EB_CA6B)
        ^ (idx as u64).wrapping_mul(0xC2B2_AE35);
    ((mix >> 16) ^ mix) as u8
}

#[allow(clippy::too_many_arguments)]
fn run_tail_stress_mode(
    cuda: &Cuda,
    coll: &TpCollective,
    stream: *mut c_void,
    data: u64,
    dst: u64,
    host: &mut [u8],
    sizes: &[usize],
    iters: usize,
    rank: u32,
) -> Result<(), String> {
    // Variable-size rolling unique byte patterns catch any RoCE/C2C packet
    // reordering or stale trailer collision across ring slot wraparound.
    for iter in 0..iters {
        let size = sizes[iter % sizes.len()];
        for (idx, b) in host[..size].iter_mut().enumerate() {
            *b = tail_stress_byte(rank, iter, idx);
        }
        cuda.htod(data, host.as_ptr() as *const c_void, size)?;
        if size <= 1024 && iter % 2 == 1 {
            unsafe { coll.allgather_inline_bytes(dst, data, size, stream) }
        } else {
            unsafe { coll.allgather_bf16(dst, data, size / 2, stream) }
        }
        .map_err(|e| format!("tail_stress iter {} size {} failed: {}", iter, size, e))?;
        cuda.dtoh(host.as_mut_ptr() as *mut c_void, dst, size * 2)?;
        ck("cuStreamSynchronize", unsafe { (cuda.stream_sync)(stream) })?;
        for idx in 0..size {
            let e0 = tail_stress_byte(0, iter, idx);
            let e1 = tail_stress_byte(1, iter, idx);
            if host[idx] != e0 || host[size + idx] != e1 {
                return Err(format!(
                    "tail_stress mismatch iter={} size={} byte={} got=({:#x},{:#x}) want=({:#x},{:#x})",
                    iter, size, idx, host[idx], host[size + idx], e0, e1
                ));
            }
        }
    }
    println!(
        "[tail_stress] flag_mode={} sizes={} iters={} OK (0 mismatches)",
        coll.flag_mode_name(),
        sizes.len(),
        iters
    );
    Ok(())
}
