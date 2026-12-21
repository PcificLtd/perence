//! Handshake and CPU proxy transport for RDMA (RoCEv2) and TCP fallback.

use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering, fence};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::TpError;
use crate::control::*;
use crate::verbs::{
    IbvWc, RDMA_INFO_FLAG_TAIL_FLAG, RDMA_INFO_FLAG_WRITE_FLAG, RdmaEndpoint, RemoteRdmaInfo,
    VerbsApi, WriteFlagReq, WriteSingleReq,
};

pub const HELLO_MAGIC: &[u8; 8] = b"NCHKTP2\0";
pub const RDMA_MAGIC: &[u8; 8] = b"NCHKRD2\0";
pub const FRAME_MAGIC: u32 = 0x5450_3246;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActualTransport {
    Rdma,
    Tcp,
}

const DEFAULT_PROXY_P_CORES: &[usize] = &[16, 17, 18, 19, 5, 6, 7, 8, 9];
const RESERVED_GPU_WORKER_CPU: usize = 15;

fn parse_cpu_list(raw: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in raw.trim().split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((a, b)) = part.split_once('-') {
            if let (Ok(a), Ok(b)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>())
                && a <= b
                && b < 4096
            {
                out.extend(a..=b);
            }
        } else if let Ok(c) = part.parse::<usize>()
            && c < 4096
        {
            out.push(c);
        }
    }
    out
}

fn online_cpus() -> Vec<usize> {
    std::fs::read_to_string("/sys/devices/system/cpu/online")
        .ok()
        .map(|s| parse_cpu_list(&s))
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| (0..20).collect())
}

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name)
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
}

fn select_proxy_cpu() -> Option<usize> {
    if let Ok(raw) = std::env::var("PERENCE_TP_PROXY_CPU")
        .or_else(|_| std::env::var("PERENCE_RDMA_CPU"))
    {
        let t = raw.trim();
        if t.eq_ignore_ascii_case("none")
            || t.eq_ignore_ascii_case("off")
            || t.eq_ignore_ascii_case("unpinned")
        {
            return None;
        }
        if let Ok(c) = t.parse::<usize>() {
            return Some(c);
        }
    }
    let online = online_cpus();
    DEFAULT_PROXY_P_CORES
        .iter()
        .copied()
        .find(|c| online.contains(c))
        .or_else(|| online.iter().copied().find(|c| *c != RESERVED_GPU_WORKER_CPU))
        .or_else(|| online.first().copied())
}

fn select_reader_cpu(proxy_cpu: Option<usize>) -> Option<usize> {
    if let Some(c) = env_usize("PERENCE_TP_READER_CPU") {
        return Some(c);
    }
    let online = online_cpus();
    DEFAULT_PROXY_P_CORES
        .iter()
        .copied()
        .find(|c| {
            online.contains(c) && Some(*c) != proxy_cpu && *c != RESERVED_GPU_WORKER_CPU
        })
        .or(proxy_cpu)
}

#[cfg(target_os = "linux")]
fn pin_current_thread(cpu: Option<usize>) {
    if let Some(cpu) = cpu {
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_ZERO(&mut set);
            libc::CPU_SET(cpu, &mut set);
            let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn pin_current_thread(_cpu: Option<usize>) {}

struct IdleWait {
    count: u32,
    since: Option<Instant>,
    spin_us: u64,
    sleep_us: u64,
}

impl IdleWait {
    fn new(spin_us: u64, sleep_us: u64) -> Self {
        Self {
            count: 0,
            since: None,
            spin_us,
            sleep_us,
        }
    }
    #[inline]
    fn reset(&mut self) {
        self.count = 0;
        self.since = None;
    }
    #[inline]
    fn wait(&mut self) {
        if self.spin_us == 0 {
            // 0 = pure busy-spin (dedicated X925 core, zero sleep/syscall jitter).
            std::hint::spin_loop();
            return;
        }
        self.count = self.count.saturating_add(1);
        if self.count <= 4096 || (self.count & 255) != 0 {
            std::hint::spin_loop();
            return;
        }
        let start = *self.since.get_or_insert_with(Instant::now);
        if start.elapsed() < Duration::from_micros(self.spin_us) {
            std::hint::spin_loop();
        } else {
            // Long idle gap (e.g. between requests): release the core.
            thread::sleep(Duration::from_micros(self.sleep_us.max(1)));
        }
    }
}

pub struct ProxyShared {
    pub ctrl_host: *mut u8,
    pub send_host: *mut u8,
    pub recv_host: *mut u8,
    pub ack_host: *mut u8,
    pub layout: AllocLayout,
    pub stop: AtomicBool,
    pub fatal: AtomicBool,
    pub fatal_msg: Mutex<Option<String>>,
    pub peer_acked: [AtomicU64; GROUPS],
    pub proxy_cpu: Option<usize>,
    pub reader_cpu: Option<usize>,
    pub spin_us: u64,
    pub sleep_us: u64,
    pub active_groups: AtomicUsize,
}

unsafe impl Send for ProxyShared {}
unsafe impl Sync for ProxyShared {}

impl ProxyShared {
    pub fn set_fatal(&self, msg: String) {
        if !self.fatal.swap(true, Ordering::SeqCst)
            && let Ok(mut g) = self.fatal_msg.lock()
        {
            *g = Some(msg);
        }
        self.stop.store(true, Ordering::SeqCst);
    }

    #[inline]
    pub unsafe fn flag_ptr(&self, group: usize, slot: usize, field_offset: usize) -> *mut u64 {
        let off = slot_ctrl_byte_offset(group, slot) + field_offset;
        unsafe { self.ctrl_host.add(off) as *mut u64 }
    }

    #[cfg(test)]
    #[inline]
    pub unsafe fn load_flag(&self, group: usize, slot: usize, idx: usize, ord: Ordering) -> u64 {
        let p = unsafe { self.flag_ptr(group, slot, idx) };
        unsafe { (*(p as *const AtomicU64)).load(ord) }
    }

    #[inline]
    pub unsafe fn load_flag_acquire(&self, group: usize, slot: usize, idx: usize) -> u64 {
        let p = unsafe { self.flag_ptr(group, slot, idx) };
        unsafe { (*(p as *const AtomicU64)).load(Ordering::Acquire) }
    }

    #[inline]
    pub unsafe fn load_flag_relaxed(&self, group: usize, slot: usize, idx: usize) -> u64 {
        let p = unsafe { self.flag_ptr(group, slot, idx) };
        unsafe { (*(p as *const AtomicU64)).load(Ordering::Relaxed) }
    }

    #[inline]
    pub unsafe fn store_flag(&self, group: usize, slot: usize, idx: usize, v: u64, ord: Ordering) {
        let p = unsafe { self.flag_ptr(group, slot, idx) };
        unsafe { (*(p as *const AtomicU64)).store(v, ord) }
    }
}

// ---------------------------------------------------------------------------
// Wire formats
// ---------------------------------------------------------------------------

fn encode_hello(rank: u32, req: u8, cap: u8) -> [u8; 32] {
    let mut b = [0u8; 32];
    b[..8].copy_from_slice(HELLO_MAGIC);
    b[8..12].copy_from_slice(&1u32.to_le_bytes());
    b[12..16].copy_from_slice(&rank.to_le_bytes());
    b[16] = req;
    b[17] = cap;
    b
}

fn decode_hello(b: &[u8; 32]) -> Result<(u32, u8, u8), TpError> {
    if &b[..8] != HELLO_MAGIC {
        return Err(TpError::Handshake("bad hello magic".into()));
    }
    let ver = u32::from_le_bytes(b[8..12].try_into().unwrap());
    if ver != 1 {
        return Err(TpError::Handshake(format!("unsupported protocol version {}", ver)));
    }
    let rank = u32::from_le_bytes(b[12..16].try_into().unwrap());
    Ok((rank, b[16], b[17]))
}

pub const MAX_RAILS: usize = 2;
pub const RDMA_EXCHANGE_BYTES: usize = 32 + MAX_RAILS * 96;

fn encode_rdma_infos(infos: &[RemoteRdmaInfo]) -> [u8; RDMA_EXCHANGE_BYTES] {
    let mut b = [0u8; RDMA_EXCHANGE_BYTES];
    b[..8].copy_from_slice(RDMA_MAGIC);
    b[8..12].copy_from_slice(&1u32.to_le_bytes());
    b[12..16].copy_from_slice(&(infos.len() as u32).to_le_bytes());
    for (idx, i) in infos.iter().take(MAX_RAILS).enumerate() {
        let base = 32 + idx * 96;
        b[base..base + 4].copy_from_slice(&i.flags.to_le_bytes());
        b[base + 4..base + 8].copy_from_slice(&i.qpn.to_le_bytes());
        b[base + 8..base + 12].copy_from_slice(&i.gid_index.to_le_bytes());
        b[base + 12..base + 16].copy_from_slice(&i.mtu.to_le_bytes());
        b[base + 16..base + 20].copy_from_slice(&i.rkey.to_le_bytes());
        b[base + 24..base + 40].copy_from_slice(&i.gid);
        b[base + 40..base + 48].copy_from_slice(&i.recv_ring_addr.to_le_bytes());
        b[base + 48..base + 56].copy_from_slice(&i.ack_addr.to_le_bytes());
        b[base + 56..base + 64].copy_from_slice(&i.slot_stride.to_le_bytes());
        b[base + 64..base + 72].copy_from_slice(&i.ctrl_addr.to_le_bytes());
    }
    b
}

fn decode_rdma_infos(b: &[u8; RDMA_EXCHANGE_BYTES]) -> Result<Vec<RemoteRdmaInfo>, TpError> {
    if &b[..8] != RDMA_MAGIC {
        return Err(TpError::Handshake("bad rdma info magic".into()));
    }
    let ver = u32::from_le_bytes(b[8..12].try_into().unwrap());
    if ver != 1 {
        return Err(TpError::Handshake(format!("unsupported rdma info version {}", ver)));
    }
    let count = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
    if count == 0 || count > MAX_RAILS {
        return Err(TpError::Handshake(format!("bad peer rail count {}", count)));
    }
    let mut out = Vec::with_capacity(count);
    for idx in 0..count {
        let base = 32 + idx * 96;
        let mut gid = [0u8; 16];
        gid.copy_from_slice(&b[base + 24..base + 40]);
        out.push(RemoteRdmaInfo {
            flags: u32::from_le_bytes(b[base..base + 4].try_into().unwrap()),
            qpn: u32::from_le_bytes(b[base + 4..base + 8].try_into().unwrap()),
            gid_index: u32::from_le_bytes(b[base + 8..base + 12].try_into().unwrap()),
            mtu: u32::from_le_bytes(b[base + 12..base + 16].try_into().unwrap()),
            rkey: u32::from_le_bytes(b[base + 16..base + 20].try_into().unwrap()),
            gid,
            recv_ring_addr: u64::from_le_bytes(b[base + 40..base + 48].try_into().unwrap()),
            ack_addr: u64::from_le_bytes(b[base + 48..base + 56].try_into().unwrap()),
            slot_stride: u64::from_le_bytes(b[base + 56..base + 64].try_into().unwrap()),
            ctrl_addr: u64::from_le_bytes(b[base + 64..base + 72].try_into().unwrap()),
        });
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameHeader {
    pub kind: u8,
    pub group: u8,
    pub seq: u64,
    pub len: u64,
}

pub fn encode_frame(h: FrameHeader) -> [u8; 24] {
    let mut b = [0u8; 24];
    b[0..4].copy_from_slice(&FRAME_MAGIC.to_le_bytes());
    b[4] = h.kind;
    b[5] = h.group;
    b[8..16].copy_from_slice(&h.seq.to_le_bytes());
    b[16..24].copy_from_slice(&h.len.to_le_bytes());
    b
}

pub fn decode_frame(b: &[u8; 24]) -> Result<FrameHeader, TpError> {
    let magic = u32::from_le_bytes(b[0..4].try_into().unwrap());
    if magic != FRAME_MAGIC {
        return Err(TpError::Handshake(format!("bad tcp frame magic {:#x}", magic)));
    }
    Ok(FrameHeader {
        kind: b[4],
        group: b[5],
        seq: u64::from_le_bytes(b[8..16].try_into().unwrap()),
        len: u64::from_le_bytes(b[16..24].try_into().unwrap()),
    })
}

fn exchange(stream: &mut TcpStream, local: &[u8], peer_len: usize) -> Result<Vec<u8>, TpError> {
    stream
        .write_all(local)
        .map_err(|e| TpError::Handshake(format!("write failed: {}", e)))?;
    stream
        .flush()
        .map_err(|e| TpError::Handshake(format!("flush failed: {}", e)))?;
    let mut buf = vec![0u8; peer_len];
    stream
        .read_exact(&mut buf)
        .map_err(|e| TpError::Handshake(format!("read failed: {}", e)))?;
    Ok(buf)
}

// ---------------------------------------------------------------------------
// Control connection
// ---------------------------------------------------------------------------

fn connect_timeout_secs() -> u64 {
    std::env::var("PERENCE_TP_HANDSHAKE_TIMEOUT_SECS")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(60)
}

fn control_connect(
    rank: u32,
    bind_ip: Option<IpAddr>,
    peer_ip: Option<IpAddr>,
    port: u16,
) -> Result<TcpStream, TpError> {
    if rank == 0 {
        let ip = bind_ip.unwrap_or(IpAddr::V4(Ipv4Addr::UNSPECIFIED));
        let addr = SocketAddr::new(ip, port);
        let listener = TcpListener::bind(addr).map_err(|e| {
            TpError::Tcp(format!("failed to bind control listener {}: {}", addr, e))
        })?;
        let (stream, _) = listener
            .accept()
            .map_err(|e| TpError::Tcp(format!("accept failed: {}", e)))?;
        listener.set_nonblocking(false).ok();
        drop(listener);
        stream.set_nodelay(true).ok();
        stream
            .set_read_timeout(Some(Duration::from_secs(30)))
            .ok();
        stream
            .set_write_timeout(Some(Duration::from_secs(30)))
            .ok();
        Ok(stream)
    } else {
        let peer = peer_ip.ok_or_else(|| {
            TpError::InvalidConfig("rank 1 requires peer_ip for control connection".into())
        })?;
        let addr = SocketAddr::new(peer, port);
        let deadline = Instant::now() + Duration::from_secs(connect_timeout_secs());
        loop {
            let _ = bind_ip;
            match TcpStream::connect(addr) {
                Ok(stream) => {
                    stream.set_nodelay(true).ok();
                    stream
                        .set_read_timeout(Some(Duration::from_secs(30)))
                        .ok();
                    stream
                        .set_write_timeout(Some(Duration::from_secs(30)))
                        .ok();
                    return Ok(stream);
                }
                Err(e) => {
                    if Instant::now() >= deadline {
                        return Err(TpError::Tcp(format!(
                            "failed to connect to {} after {}s: {}",
                            addr,
                            connect_timeout_secs(),
                            e
                        )));
                    }
                    thread::sleep(Duration::from_millis(50));
                }
            }
        }
    }
}

fn probe_verbs(
    bind_ip: Option<IpAddr>,
    ib_dev: Option<&str>,
    gid_index: Option<u32>,
) -> Result<Arc<VerbsApi>, TpError> {
    let api = VerbsApi::load()?;
    let sels = VerbsApi::select_rails(&api, bind_ip, ib_dev, gid_index, 1)?;
    drop(sels);
    Ok(api)
}

// ---------------------------------------------------------------------------
// RDMA proxy
// ---------------------------------------------------------------------------

pub fn parse_single_rail_max() -> usize {
    env_usize("PERENCE_TP_SINGLE_RAIL_MAX_BYTES").unwrap_or(DEFAULT_SINGLE_RAIL_MAX_BYTES)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlagMode {
    Imm,
    WriteFlag,
    TailFlag,
}

pub fn parse_flag_mode(raw: Option<&str>) -> FlagMode {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("imm" | "with_imm" | "legacy" | "0" | "false" | "off") => FlagMode::Imm,
        Some("tail" | "tail_flag" | "write_flag_tail" | "inline_tail") => FlagMode::TailFlag,
        _ => FlagMode::WriteFlag,
    }
}

fn split_dual_len(len: usize) -> usize {
    let raw = len / 2;
    if len >= 128 {
        raw.div_ceil(64) * 64
    } else {
        raw
    }
    .min(len - 1)
}

fn drain_write_flag_cq(
    shared: &ProxyShared,
    links: &[(RdmaEndpoint, RemoteRdmaInfo)],
    in_flight_wrs: &mut [usize; MAX_RAILS],
    signaled_in_flight: &mut [usize; MAX_RAILS],
    wcs: &mut [IbvWc; 16],
) -> bool {
    for (r, link) in links.iter().enumerate() {
        if signaled_in_flight[r] == 0 {
            continue;
        }
        match link.0.poll_cq(wcs) {
            Ok(n) => {
                for wc in &wcs[..n] {
                    if wc.status != 0 {
                        shared.set_fatal(format!(
                            "IBV WC error rail={} status={} opcode={} vendor_err={:#x} qp={}",
                            r, wc.status, wc.opcode, wc.vendor_err, wc.qp_num
                        ));
                        return false;
                    }
                    let retired = wc.wr_id as usize;
                    in_flight_wrs[r] = in_flight_wrs[r].saturating_sub(retired);
                    signaled_in_flight[r] = signaled_in_flight[r].saturating_sub(1);
                }
            }
            Err(e) => {
                shared.set_fatal(format!("poll_cq rail {} failed: {}", r, e));
                return false;
            }
        }
    }
    true
}

/// Zero-RQ, zero-RX-poll, zero-ACK RDMA proxy loop using either:
/// - 1-WR single `RDMA_WRITE` with an embedded trailing 8-byte generation word
///   (single-rail messages in `tail_flag` mode), or
/// - chained pure `RDMA_WRITE` + 8-byte inline flag writes directly into the
///   peer's cache-line-isolated `SLOT_PEER_READY` / `SLOT_PEER_READY_R1` fields.
fn rdma_proxy_write_flag_loop(
    shared: Arc<ProxyShared>,
    mut links: Vec<(RdmaEndpoint, RemoteRdmaInfo)>,
    use_tail_flag: bool,
) {
    pin_current_thread(shared.proxy_cpu);
    let nrails = links.len();
    let nslots = shared.layout.nslots;
    let single_rail_max = parse_single_rail_max();
    let send_host = shared.send_host;
    let r0_rkey = links[0].1.rkey;
    let r0_recv_ring = links[0].1.recv_ring_addr;
    let r0_ctrl = links[0].1.ctrl_addr;
    let (r1_rkey, r1_ctrl) = if nrails == 2 {
        (links[1].1.rkey, links[1].1.ctrl_addr)
    } else {
        (0, 0)
    };
    let mut next_send_seq = [1u64; GROUPS];
    let mut in_flight_wrs = [0usize; MAX_RAILS];
    let mut signaled_in_flight = [0usize; MAX_RAILS];
    let mut unsignaled_wrs = [0usize; MAX_RAILS];
    let mut sent_first = [false; MAX_RAILS];
    let mut idle = IdleWait::new(shared.spin_us, shared.sleep_us);
    let mut wcs = [IbvWc::default(); 16];
    let stride = shared.layout.slot_stride;
    // Signal 1 out of every 16 chained (wr0+wr1) pairs = 32 WQEs retired per CQE.
    const UNSIGNALED_WR_BATCH: usize = 30;
    const SQ_HIGH_WATER_WRS: usize = 224;
    const SQ_OPPORTUNISTIC_DRAIN_WRS: usize = 64;

    'outer: loop {
        if shared.stop.load(Ordering::Relaxed) {
            break;
        }
        let mut did = false;
        let active_groups = shared.active_groups.load(Ordering::Relaxed).clamp(1, GROUPS);

        for (g, seq_ref) in next_send_seq.iter_mut().enumerate().take(active_groups) {
            loop {
                let seq = *seq_ref;
                let slot = ((seq - 1) as usize) % nslots;
                let packed = unsafe { shared.load_flag_relaxed(g, slot, SLOT_LOCAL_READY) };
                if (packed >> LOCAL_READY_SEQ_SHIFT) < seq {
                    break;
                }
                fence(Ordering::Acquire);
                let len = (packed & LOCAL_READY_LEN_MASK) as usize;
                if len == 0 || len > stride {
                    shared.set_fatal(format!(
                        "bad len {} for group {} seq {} (stride {})",
                        len, g, seq, stride
                    ));
                    break 'outer;
                }
                let use_tail = use_tail_flag && tail_flag_eligible(len, single_rail_max, stride);
                let dual = !use_tail && nrails == 2 && len > single_rail_max;
                let active_rails = if dual { 2 } else { 1 };
                let wrs_needed = if use_tail { 1 } else { 2 };
                while (0..active_rails).any(|r| in_flight_wrs[r] + wrs_needed > SQ_HIGH_WATER_WRS) {
                    if shared.stop.load(Ordering::Relaxed) {
                        break 'outer;
                    }
                    if !drain_write_flag_cq(
                        &shared,
                        &links,
                        &mut in_flight_wrs,
                        &mut signaled_in_flight,
                        &mut wcs,
                    ) {
                        break 'outer;
                    }
                    std::hint::spin_loop();
                }

                let gs = shared.layout.global_slot_offset(g, slot);
                let local_base = unsafe { send_host.add(gs) as u64 };
                let remote_base = r0_recv_ring + gs as u64;

                if use_tail {
                    let wire_len = tail_flag_offset(len) + 8;
                    let sig0 = !sent_first[0] || unsignaled_wrs[0] >= UNSIGNALED_WR_BATCH;
                    let retire0 = unsignaled_wrs[0] + 1;
                    if let Err(e) = links[0].0.post_write_single(&WriteSingleReq {
                        local_addr: local_base,
                        len: wire_len as u32,
                        remote_addr: remote_base,
                        remote_rkey: r0_rkey,
                        signaled: sig0,
                        wr_id: retire0 as u64,
                    }) {
                        shared.set_fatal(format!("post RDMA tail_flag rail0 failed: {}", e));
                        break 'outer;
                    }
                    sent_first[0] = true;
                    in_flight_wrs[0] += 1;
                    if sig0 {
                        signaled_in_flight[0] += 1;
                        unsignaled_wrs[0] = 0;
                    } else {
                        unsignaled_wrs[0] = retire0;
                    }
                } else {
                    let ctrl_off = slot_ctrl_byte_offset(g, slot) as u64;
                    let flag0 = rdma_flag_pack(seq, dual);
                    let remote_flag0 = r0_ctrl + ctrl_off + SLOT_PEER_READY as u64;

                    let sig0 = !sent_first[0] || unsignaled_wrs[0] >= UNSIGNALED_WR_BATCH;
                    let retire0 = unsignaled_wrs[0] + 2;
                    let len0 = if dual { split_dual_len(len) } else { len };
                    if let Err(e) = links[0].0.post_write_with_flag(&WriteFlagReq {
                        local_addr: local_base,
                        len: len0 as u32,
                        remote_addr: remote_base,
                        remote_rkey: r0_rkey,
                        flag_val: flag0,
                        remote_flag_addr: remote_flag0,
                        signaled: sig0,
                        wr_id: retire0 as u64,
                    }) {
                        shared.set_fatal(format!("post RDMA write_flag rail0 failed: {}", e));
                        break 'outer;
                    }
                    sent_first[0] = true;
                    in_flight_wrs[0] += 2;
                    if sig0 {
                        signaled_in_flight[0] += 1;
                        unsignaled_wrs[0] = 0;
                    } else {
                        unsignaled_wrs[0] = retire0;
                    }

                    if dual {
                        let remote_flag1 = r1_ctrl + ctrl_off + SLOT_PEER_READY_R1 as u64;
                        let sig1 = !sent_first[1] || unsignaled_wrs[1] >= UNSIGNALED_WR_BATCH;
                        let retire1 = unsignaled_wrs[1] + 2;
                        let len1 = len - len0;
                        if let Err(e) = links[1].0.post_write_with_flag(&WriteFlagReq {
                            local_addr: local_base + len0 as u64,
                            len: len1 as u32,
                            remote_addr: remote_base + len0 as u64,
                            remote_rkey: r1_rkey,
                            flag_val: seq,
                            remote_flag_addr: remote_flag1,
                            signaled: sig1,
                            wr_id: retire1 as u64,
                        }) {
                            shared.set_fatal(format!("post RDMA write_flag rail1 failed: {}", e));
                            break 'outer;
                        }
                        sent_first[1] = true;
                        in_flight_wrs[1] += 2;
                        if sig1 {
                            signaled_in_flight[1] += 1;
                            unsignaled_wrs[1] = 0;
                        } else {
                            unsignaled_wrs[1] = retire1;
                        }
                    }
                }

                *seq_ref += 1;
                did = true;
            }
        }

        // Drain CQEs during idle gaps (zero latency cost on hot TX path) or when
        // any rail's SQ crosses the opportunistic drain mark. Only calls poll_cq
        // when at least one signaled WR is outstanding on that rail.
        let has_sig = (0..nrails).any(|r| signaled_in_flight[r] > 0);
        let need_drain = has_sig
            && (!did || (0..nrails).any(|r| in_flight_wrs[r] >= SQ_OPPORTUNISTIC_DRAIN_WRS));
        if need_drain
            && !drain_write_flag_cq(
                &shared,
                &links,
                &mut in_flight_wrs,
                &mut signaled_in_flight,
                &mut wcs,
            )
        {
            break 'outer;
        }

        if did {
            idle.reset();
        } else {
            idle.wait();
        }
    }
}

fn rdma_proxy_loop(
    shared: Arc<ProxyShared>,
    links: Vec<(RdmaEndpoint, RemoteRdmaInfo)>,
) {
    pin_current_thread(shared.proxy_cpu);
    let nrails = links.len();
    let nslots = shared.layout.nslots;
    let single_rail_max = parse_single_rail_max();
    let ack_batch = (nslots / 2).max(1) as u64;
    let mut next_send_seq = [1u64; GROUPS];
    let mut next_ack_seq = [1u64; GROUPS];
    let mut pending_ack = [0u64; GROUPS];
    // Rail 0 carries every data message in seq order; rail 1 carries only the
    // second half of dual-rail messages. Per-slot masks tolerate rail1 arriving
    // before or after rail0 as well as one-seq cross-rail reordering.
    let mut rail0_seq = [1u64; GROUPS];
    let mut pending_seq = [[0u64; NSLOTS_MAX]; GROUPS];
    let mut pending_mask = [[0u32; NSLOTS_MAX]; GROUPS];
    let mut send_mask = [[0u32; NSLOTS_MAX]; GROUPS];
    let mut idle = IdleWait::new(shared.spin_us, shared.sleep_us);
    let mut wcs = [IbvWc::default(); 16];
    let stride = shared.layout.slot_stride;

    'outer: loop {
        if shared.stop.load(Ordering::Relaxed) {
            break;
        }
        let mut did = false;

        // 1) Send data + batched ack credits for each stream group (checked first so
        // newly staged GPU buffers are posted with minimum latency).
        for g in 0..GROUPS {
            let seq = next_send_seq[g];
            let slot = ((seq - 1) as usize) % nslots;
            let acked = shared.peer_acked[g].load(Ordering::Acquire);
            if seq <= acked.saturating_add(nslots as u64) {
                let packed = unsafe { shared.load_flag_acquire(g, slot, SLOT_LOCAL_READY) };
                let ready_seq = packed >> LOCAL_READY_SEQ_SHIFT;
                if ready_seq >= seq {
                    let len = (packed & LOCAL_READY_LEN_MASK) as usize;
                    if len == 0 || len > stride {
                        shared.set_fatal(format!(
                            "bad len {} for group {} seq {} (stride {})",
                            len, g, seq, stride
                        ));
                        break 'outer;
                    }
                    let gs = shared.layout.global_slot_offset(g, slot);
                    let local_base = unsafe { shared.send_host.add(gs) as u64 };
                    let remote_base = links[0].1.recv_ring_addr + gs as u64;
                    let dual = nrails == 2 && len > single_rail_max;
                    let imm = ((g as u32) << 30)
                        | (if dual { 1u32 << 29 } else { 0 })
                        | ((slot as u32) << 25);
                    let data_wr_id = (1u64 << 63)
                        | ((dual as u64) << 62)
                        | ((g as u64) << 60)
                        | ((slot as u64) << 56)
                        | (seq & ((1u64 << 56) - 1));
                    if dual {
                        let split = split_dual_len(len);
                        let len1 = len - split;
                        if let Err(e) = links[0].0.post_write_with_imm(
                            local_base,
                            split as u32,
                            remote_base,
                            links[0].1.rkey,
                            imm,
                            data_wr_id,
                        ) {
                            shared.set_fatal(format!("post RDMA write rail0 failed: {}", e));
                            break 'outer;
                        }
                        if let Err(e) = links[1].0.post_write_with_imm(
                            local_base + split as u64,
                            len1 as u32,
                            remote_base + split as u64,
                            links[1].1.rkey,
                            imm,
                            data_wr_id,
                        ) {
                            shared.set_fatal(format!("post RDMA write rail1 failed: {}", e));
                            break 'outer;
                        }
                    } else if let Err(e) = links[0].0.post_write_with_imm(
                        local_base,
                        len as u32,
                        remote_base,
                        links[0].1.rkey,
                        imm,
                        data_wr_id,
                    ) {
                        shared.set_fatal(format!("post RDMA write rail0 failed: {}", e));
                        break 'outer;
                    }
                    next_send_seq[g] += 1;
                    did = true;
                }
            }

            let aseq = next_ack_seq[g];
            let aslot = ((aseq - 1) as usize) % nslots;
            let consumed = unsafe { shared.load_flag_acquire(g, aslot, SLOT_CONSUMED) };
            if consumed >= aseq {
                pending_ack[g] += consumed - aseq + 1;
                next_ack_seq[g] = consumed + 1;
            }
            if pending_ack[g] >= ack_batch || (pending_ack[g] > 0 && nslots <= 1) {
                let delta = pending_ack[g].min(0xffff);
                pending_ack[g] -= delta;
                let local_addr = shared.ack_host as u64;
                if let Err(e) = links[0].0.post_write_with_imm(
                    local_addr,
                    1,
                    links[0].1.ack_addr,
                    links[0].1.rkey,
                    0x8000_0000u32 | ((g as u32) << 30) | (delta as u32),
                    0,
                ) {
                    shared.set_fatal(format!("post RDMA ack failed: {}", e));
                    break 'outer;
                }
                did = true;
            }
        }

        // 2) Drain completion queues on all rails.
        for (r, link) in links.iter().enumerate() {
            let ep = &link.0;
            match ep.poll_cq(&mut wcs) {
                Ok(n) => {
                    for wc in &wcs[..n] {
                        if wc.status != 0 {
                            shared.set_fatal(format!(
                                "IBV WC error rail={} status={} opcode={} vendor_err={:#x} qp={}",
                                r, wc.status, wc.opcode, wc.vendor_err, wc.qp_num
                            ));
                            break 'outer;
                        }
                        if wc.opcode & 0x80 != 0 {
                            let imm = u32::from_be(wc.imm_data);
                            let kind = imm >> 31;
                            let group = ((imm >> 30) & 1) as usize;
                            if group >= GROUPS {
                                shared.set_fatal(format!("bad imm group {}", group));
                                break 'outer;
                            }
                            if kind == 0 {
                                let dual = ((imm >> 29) & 1) != 0;
                                let slot = ((imm >> 25) & 0xf) as usize;
                                if slot >= nslots {
                                    shared.set_fatal(format!(
                                        "bad slot {} in imm (nslots {})",
                                        slot, nslots
                                    ));
                                    break 'outer;
                                }
                                if r == 0 {
                                    let seq = rail0_seq[group];
                                    rail0_seq[group] += 1;
                                    let expect_slot = ((seq - 1) as usize) % nslots;
                                    if slot != expect_slot {
                                        shared.set_fatal(format!(
                                            "rail0 slot mismatch group {} seq {} slot {} expect {}",
                                            group, seq, slot, expect_slot
                                        ));
                                        break 'outer;
                                    }
                                    if dual {
                                        if pending_mask[group][slot] & 1 != 0 {
                                            shared.set_fatal(format!(
                                                "duplicate dual rail0 arrival group {} seq {}",
                                                group, seq
                                            ));
                                            break 'outer;
                                        }
                                        pending_seq[group][slot] = seq;
                                        pending_mask[group][slot] |= 1;
                                        if pending_mask[group][slot] == 3 {
                                            pending_mask[group][slot] = 0;
                                            unsafe {
                                                shared.store_flag(
                                                    group,
                                                    slot,
                                                    SLOT_PEER_READY,
                                                    seq,
                                                    Ordering::Release,
                                                );
                                            }
                                        }
                                    } else if pending_mask[group][slot] != 0 {
                                        shared.set_fatal(format!(
                                            "single arrival collides with pending dual group {} seq {}",
                                            group, seq
                                        ));
                                        break 'outer;
                                    } else {
                                        unsafe {
                                            shared.store_flag(
                                                group,
                                                slot,
                                                SLOT_PEER_READY,
                                                seq,
                                                Ordering::Release,
                                            );
                                        }
                                    }
                                } else {
                                    if !dual {
                                        shared.set_fatal(format!(
                                            "rail1 data without dual flag group {}",
                                            group
                                        ));
                                        break 'outer;
                                    }
                                    if pending_mask[group][slot] & 2 != 0 {
                                        shared.set_fatal(format!(
                                            "duplicate dual rail1 arrival group {} slot {}",
                                            group, slot
                                        ));
                                        break 'outer;
                                    }
                                    pending_mask[group][slot] |= 2;
                                    if pending_mask[group][slot] == 3 {
                                        let seq = pending_seq[group][slot];
                                        pending_mask[group][slot] = 0;
                                        unsafe {
                                            shared.store_flag(
                                                group,
                                                slot,
                                                SLOT_PEER_READY,
                                                seq,
                                                Ordering::Release,
                                            );
                                        }
                                    }
                                }
                            } else {
                                let delta = (imm & 0xffff).max(1) as u64;
                                let prev =
                                    shared.peer_acked[group].fetch_add(delta, Ordering::AcqRel);
                                let new_acked = prev + delta;
                                for a in (prev + 1)..=new_acked {
                                    let aslot = ((a - 1) as usize) % nslots;
                                    unsafe {
                                        shared.store_flag(
                                            group,
                                            aslot,
                                            SLOT_PEER_DONE,
                                            a,
                                            Ordering::Release,
                                        );
                                    }
                                }
                            }
                            if let Err(e) = ep.post_recv_one() {
                                shared.set_fatal(format!("repost recv failed: {}", e));
                                break 'outer;
                            }
                        } else if wc.wr_id != 0 {
                            // Data RDMA write completion.
                            let wr = wc.wr_id;
                            let dual = ((wr >> 62) & 1) != 0;
                            let group = ((wr >> 60) & 3) as usize;
                            let slot = ((wr >> 56) & 0xf) as usize;
                            let seq = wr & ((1u64 << 56) - 1);
                            if group >= GROUPS || slot >= nslots || seq == 0 {
                                shared.set_fatal(format!("bad send wr_id {:#x}", wr));
                                break 'outer;
                            }
                            if dual {
                                if r == 0 {
                                    if send_mask[group][slot] & 1 != 0 {
                                        shared.set_fatal(format!(
                                            "duplicate rail0 send completion group {} seq {}",
                                            group, seq
                                        ));
                                        break 'outer;
                                    }
                                    send_mask[group][slot] |= 1;
                                } else {
                                    if send_mask[group][slot] & 2 != 0 {
                                        shared.set_fatal(format!(
                                            "duplicate rail1 send completion group {} seq {}",
                                            group, seq
                                        ));
                                        break 'outer;
                                    }
                                    send_mask[group][slot] |= 2;
                                }
                                if send_mask[group][slot] == 3 {
                                    send_mask[group][slot] = 0;
                                    unsafe {
                                        shared.store_flag(
                                            group,
                                            slot,
                                            SLOT_LOCAL_SENT,
                                            seq,
                                            Ordering::Release,
                                        );
                                    }
                                }
                            } else {
                                if r != 0 {
                                    shared.set_fatal(
                                        "single-rail send completion on non-primary rail".into(),
                                    );
                                    break 'outer;
                                }
                                unsafe {
                                    shared.store_flag(
                                        group,
                                        slot,
                                        SLOT_LOCAL_SENT,
                                        seq,
                                        Ordering::Release,
                                    );
                                }
                            }
                        }
                        did = true;
                    }
                }
                Err(e) => {
                    shared.set_fatal(format!("poll_cq rail {} failed: {}", r, e));
                    break;
                }
            }
        }

        if did {
            idle.reset();
        } else {
            idle.wait();
        }
    }
}

// ---------------------------------------------------------------------------
// TCP proxy + reader
// ---------------------------------------------------------------------------

fn tcp_reader_loop(shared: Arc<ProxyShared>, mut stream: TcpStream) {
    pin_current_thread(shared.reader_cpu);
    let mut expected_recv_seq = [1u64; GROUPS];
    let stride = shared.layout.slot_stride;
    let nslots = shared.layout.nslots;
    loop {
        if shared.stop.load(Ordering::Relaxed) {
            break;
        }
        let mut hdr = [0u8; 24];
        if let Err(e) = stream.read_exact(&mut hdr) {
            if !shared.stop.load(Ordering::Relaxed) {
                shared.set_fatal(format!("tcp reader header failed: {}", e));
            }
            break;
        }
        let fh = match decode_frame(&hdr) {
            Ok(h) => h,
            Err(e) => {
                shared.set_fatal(format!("tcp reader {}", e));
                break;
            }
        };
        let g = fh.group as usize;
        if g >= GROUPS {
            shared.set_fatal(format!("tcp reader bad group {}", g));
            break;
        }
        if fh.kind == 0 {
            let want = expected_recv_seq[g];
            if fh.seq != want {
                shared.set_fatal(format!(
                    "tcp reader seq mismatch group {} got {} want {}",
                    g, fh.seq, want
                ));
                break;
            }
            let len = fh.len as usize;
            if len == 0 || len > stride {
                shared.set_fatal(format!("tcp reader bad len {}", len));
                break;
            }
            let slot = ((want - 1) as usize) % nslots;
            let gs = shared.layout.global_slot_offset(g, slot);
            let slice = unsafe {
                std::slice::from_raw_parts_mut(shared.recv_host.add(gs), len)
            };
            if let Err(e) = stream.read_exact(slice) {
                if !shared.stop.load(Ordering::Relaxed) {
                    shared.set_fatal(format!("tcp reader payload failed: {}", e));
                }
                break;
            }
            fence(Ordering::SeqCst);
            unsafe {
                shared.store_flag(g, slot, SLOT_PEER_READY, want, Ordering::Release);
            }
            expected_recv_seq[g] += 1;
        } else {
            let new_acked = shared.peer_acked[g].fetch_add(1, Ordering::AcqRel) + 1;
            let aslot = ((new_acked - 1) as usize) % nslots;
            fence(Ordering::SeqCst);
            unsafe {
                shared.store_flag(g, aslot, SLOT_PEER_DONE, new_acked, Ordering::Release);
            }
        }
    }
}

fn tcp_proxy_loop(shared: Arc<ProxyShared>, mut stream: TcpStream, reader: JoinHandle<()>) {
    pin_current_thread(shared.proxy_cpu);
    let mut next_send_seq = [1u64; GROUPS];
    let mut next_ack_seq = [1u64; GROUPS];
    let stride = shared.layout.slot_stride;
    let nslots = shared.layout.nslots;
    let mut idle = IdleWait::new(shared.spin_us, shared.sleep_us);

    // Send any data/ack frames that are already ready. During normal operation
    // this is called every loop; during shutdown it drains the last frames
    // before the socket is closed.
    let try_send = |next_send_seq: &mut [u64; GROUPS],
                        next_ack_seq: &mut [u64; GROUPS],
                        stream: &mut TcpStream|
     -> Result<bool, TpError> {
        let mut did = false;
        for (g, seq_ref) in next_send_seq.iter_mut().enumerate().take(GROUPS) {
            loop {
                let seq = *seq_ref;
                let slot = ((seq - 1) as usize) % nslots;
                let acked = shared.peer_acked[g].load(Ordering::Acquire);
                if seq > acked.saturating_add(nslots as u64) {
                    break;
                }
                let packed = unsafe { shared.load_flag_relaxed(g, slot, SLOT_LOCAL_READY) };
                if (packed >> LOCAL_READY_SEQ_SHIFT) < seq {
                    break;
                }
                fence(Ordering::Acquire);
                let len = packed & LOCAL_READY_LEN_MASK;
                if len == 0 || len as usize > stride {
                    return Err(TpError::Proxy(format!(
                        "tcp writer bad len {} for group {} seq {}",
                        len, g, seq
                    )));
                }
                fence(Ordering::SeqCst);
                let gs = shared.layout.global_slot_offset(g, slot);
                let slice = unsafe {
                    std::slice::from_raw_parts(shared.send_host.add(gs), len as usize)
                };
                let hdr = encode_frame(FrameHeader {
                    kind: 0,
                    group: g as u8,
                    seq,
                    len,
                });
                stream.write_all(&hdr).and_then(|_| stream.write_all(slice))?;
                fence(Ordering::SeqCst);
                unsafe {
                    shared.store_flag(g, slot, SLOT_LOCAL_SENT, seq, Ordering::Release);
                }
                *seq_ref += 1;
                did = true;
            }
            loop {
                let aseq = next_ack_seq[g];
                let aslot = ((aseq - 1) as usize) % nslots;
                let consumed = unsafe { shared.load_flag_relaxed(g, aslot, SLOT_CONSUMED) };
                if consumed < aseq {
                    break;
                }
                fence(Ordering::Acquire);
                let hdr = encode_frame(FrameHeader {
                    kind: 1,
                    group: g as u8,
                    seq: aseq,
                    len: 0,
                });
                stream.write_all(&hdr)?;
                next_ack_seq[g] += 1;
                did = true;
            }
        }
        Ok(did)
    };

    loop {
        if shared.stop.load(Ordering::Relaxed) {
            // Graceful drain: send frames that were already published before
            // teardown, so the peer's final handoff is not lost.
            let _ = try_send(&mut next_send_seq, &mut next_ack_seq, &mut stream);
            break;
        }
        match try_send(&mut next_send_seq, &mut next_ack_seq, &mut stream) {
            Ok(true) => idle.reset(),
            Ok(false) => idle.wait(),
            Err(e) => {
                if !shared.stop.load(Ordering::Relaxed) {
                    shared.set_fatal(format!("tcp writer failed: {}", e));
                }
                break;
            }
        }
    }
    // Wake the reader and let it observe EOF/shutdown before joining.
    let _ = stream.shutdown(std::net::Shutdown::Both);
    let _ = reader.join();
}

// ---------------------------------------------------------------------------
// Start transport
// ---------------------------------------------------------------------------

pub struct TransportStart {
    pub shared: Arc<ProxyShared>,
    pub proxy_thread: JoinHandle<()>,
    pub kind: ActualTransport,
    pub write_flag_mode: bool,
    pub tail_flag_mode: bool,
}

pub struct TransportParams<'a> {
    pub rank: u32,
    pub size: u32,
    pub bind_ip: Option<IpAddr>,
    pub peer_ip: Option<IpAddr>,
    pub tcp_port: u16,
    pub ib_device: Option<&'a str>,
    pub gid_index: Option<u32>,
    pub transport: crate::TpTransport,
    pub host_base: *mut u8,
    pub layout: AllocLayout,
}

pub fn start_transport(p: &TransportParams<'_>) -> Result<TransportStart, TpError> {
    let TransportParams {
        rank,
        size,
        bind_ip,
        peer_ip,
        tcp_port,
        ib_device,
        gid_index,
        transport: transport_req,
        host_base,
        layout,
    } = *p;
    let req_byte = match transport_req {
        crate::TpTransport::Auto => 0u8,
        crate::TpTransport::Rdma => 1u8,
        crate::TpTransport::Tcp => 2u8,
    };
    let mut ctrl = control_connect(rank, bind_ip, peer_ip, tcp_port)?;
    ctrl.set_nodelay(true).ok();

    let cap_res: Result<(), TpError> = if transport_req == crate::TpTransport::Tcp {
        Err(TpError::RdmaUnavailable("tcp requested".into()))
    } else {
        probe_verbs(bind_ip, ib_device, gid_index).map(|_| ())
    };
    let local_cap = cap_res.is_ok();
    let hello = encode_hello(rank, req_byte, if local_cap { 1 } else { 0 });
    let peer_buf = exchange(&mut ctrl, &hello, 32)?;
    let (peer_rank, peer_req, peer_cap) = decode_hello(peer_buf.as_slice().try_into().unwrap())?;
    if peer_rank >= size || peer_rank == rank {
        return Err(TpError::Handshake(format!(
            "peer rank {} invalid for rank {} size {}",
            peer_rank, rank, size
        )));
    }
    let eligible = local_cap && peer_cap == 1;
    if (req_byte == 1 && peer_req == 2) || (req_byte == 2 && peer_req == 1) {
        return Err(TpError::Handshake(format!(
            "peer requested transport {} but local requested {}",
            peer_req, req_byte
        )));
    }
    let wants_rdma = req_byte == 1 || peer_req == 1;
    let wants_tcp = req_byte == 2 || peer_req == 2;
    let kind = if wants_tcp {
        ActualTransport::Tcp
    } else if wants_rdma {
        if !eligible {
            let detail = match &cap_res {
                Err(e) => e.to_string(),
                Ok(()) => "peer has no usable RDMA device".to_string(),
            };
            return Err(TpError::RdmaUnavailable(detail));
        }
        ActualTransport::Rdma
    } else if eligible {
        ActualTransport::Rdma
    } else {
        ActualTransport::Tcp
    };

    unsafe {
        let ctrl_host = host_base;
        let send_host = host_base.add(layout.send_offset);
        let recv_host = host_base.add(layout.recv_offset);
        let ack_host = host_base.add(layout.ack_offset);
        *ack_host = 0;

        let proxy_cpu = select_proxy_cpu();
        let reader_cpu = select_reader_cpu(proxy_cpu);
        let spin_us = env_usize("PERENCE_TP_PROXY_SPIN_US")
            .map(|v| v as u64)
            .unwrap_or(DEFAULT_PROXY_SPIN_US);
        let sleep_us = env_usize("PERENCE_TP_PROXY_SLEEP_US").unwrap_or(50) as u64;
        let shared = Arc::new(ProxyShared {
            ctrl_host,
            send_host,
            recv_host,
            ack_host,
            layout,
            stop: AtomicBool::new(false),
            fatal: AtomicBool::new(false),
            fatal_msg: Mutex::new(None),
            peer_acked: [AtomicU64::new(0), AtomicU64::new(0)],
            proxy_cpu,
            reader_cpu,
            spin_us,
            sleep_us,
            active_groups: AtomicUsize::new(GROUPS),
        });

        match kind {
            ActualTransport::Rdma => {
                let api = VerbsApi::load().map_err(|e| {
                    TpError::RdmaUnavailable(format!("verbs load at setup failed: {}", e))
                })?;
                let max_rails = if ib_device.is_some() {
                    1
                } else {
                    std::env::var("PERENCE_TP_RAILS")
                        .ok()
                        .and_then(|s| s.trim().parse::<usize>().ok())
                        .unwrap_or(MAX_RAILS)
                        .clamp(1, MAX_RAILS)
                };
                let sels = VerbsApi::select_rails(&api, bind_ip, ib_device, gid_index, max_rails)?;
                let mr_len = layout.total_bytes;
                let rq_dummy = host_base.add(layout.rq_dummy_offset) as *mut std::ffi::c_void;
                let mut eps = Vec::with_capacity(sels.len());
                for sel in sels {
                    eps.push(RdmaEndpoint::new(
                        sel,
                        host_base as *mut std::ffi::c_void,
                        mr_len,
                        rq_dummy,
                        layout.slot_stride,
                    )?);
                }
                let requested_mode =
                    parse_flag_mode(std::env::var("PERENCE_TP_RDMA_FLAG_MODE").ok().as_deref());
                let local_want_wf = requested_mode != FlagMode::Imm
                    && layout.nslots >= 2
                    && eps.iter().all(|e| e.max_inline_data >= 8);
                let local_want_tail = local_want_wf && requested_mode == FlagMode::TailFlag;
                let local_flags = (if local_want_wf {
                    RDMA_INFO_FLAG_WRITE_FLAG
                } else {
                    0
                }) | (if local_want_tail {
                    RDMA_INFO_FLAG_TAIL_FLAG
                } else {
                    0
                });
                let local_infos: Vec<RemoteRdmaInfo> = eps
                    .iter()
                    .map(|ep| {
                        ep.local_info(
                            recv_host as u64,
                            ack_host as u64,
                            layout.slot_stride as u64,
                            ctrl_host as u64,
                            local_flags,
                        )
                    })
                    .collect();
                let local_buf = encode_rdma_infos(&local_infos);
                let peer_buf = exchange(&mut ctrl, &local_buf, RDMA_EXCHANGE_BYTES)?;
                let mut peer_infos =
                    decode_rdma_infos(peer_buf.as_slice().try_into().unwrap())?;
                let active = eps.len().min(peer_infos.len());
                eps.truncate(active);
                peer_infos.truncate(active);
                let use_write_flag = local_want_wf
                    && peer_infos
                        .iter()
                        .all(|i| (i.flags & RDMA_INFO_FLAG_WRITE_FLAG) != 0 && i.ctrl_addr != 0);
                let use_tail_flag = use_write_flag
                    && local_want_tail
                    && peer_infos
                        .iter()
                        .all(|i| (i.flags & RDMA_INFO_FLAG_TAIL_FLAG) != 0);
                for info in &peer_infos {
                    if info.slot_stride as usize != layout.slot_stride {
                        return Err(TpError::Handshake(format!(
                            "slot stride mismatch local {} peer {}",
                            layout.slot_stride, info.slot_stride
                        )));
                    }
                }
                let mut connect_res = Ok(());
                for i in 0..active {
                    if let Err(e) = eps[i].connect(&peer_infos[i], !use_write_flag) {
                        connect_res = Err(e);
                        break;
                    }
                }
                // Exchange setup status so a one-sided QP failure fails cleanly on both ranks.
                let status = if connect_res.is_ok() { [1u8] } else { [0u8] };
                let _ = ctrl.write_all(&status);
                let _ = ctrl.flush();
                let mut peer_status = [0u8; 1];
                let peer_read = ctrl.read_exact(&mut peer_status);
                connect_res?;
                if peer_read.is_err() || peer_status[0] != 1 {
                    return Err(TpError::Handshake(
                        "peer failed to bring up RDMA QPs".into(),
                    ));
                }
                let shared_clone = Arc::clone(&shared);
                let _ = ctrl.shutdown(std::net::Shutdown::Both);
                drop(ctrl);
                let inline_min = eps.iter().map(|e| e.max_inline_data).min().unwrap_or(0);
                let links: Vec<(RdmaEndpoint, RemoteRdmaInfo)> =
                    eps.into_iter().zip(peer_infos).collect();
                let mode_str = if use_tail_flag {
                    "tail_flag"
                } else if use_write_flag {
                    "write_flag"
                } else {
                    "imm"
                };
                eprintln!(
                    "[nemochonk-rdma rank {}] RDMA rails active: {} mode={} inline_max={} single_rail_max={} spin_us={} proxy_cpu={:?} nslots={}",
                    rank,
                    links.len(),
                    mode_str,
                    inline_min,
                    parse_single_rail_max(),
                    spin_us,
                    proxy_cpu,
                    layout.nslots,
                );
                let handle = thread::Builder::new()
                    .name("nemochonk-rdma-proxy".into())
                    .spawn(move || {
                        if use_write_flag {
                            rdma_proxy_write_flag_loop(shared_clone, links, use_tail_flag);
                        } else {
                            rdma_proxy_loop(shared_clone, links);
                        }
                    })
                    .map_err(|e| TpError::Proxy(format!("spawn rdma proxy failed: {}", e)))?;
                Ok(TransportStart {
                    shared,
                    proxy_thread: handle,
                    kind,
                    write_flag_mode: use_write_flag,
                    tail_flag_mode: use_tail_flag,
                })
            }
            ActualTransport::Tcp => {
                ctrl.set_read_timeout(None).ok();
                ctrl.set_write_timeout(None).ok();
                let read_stream = ctrl
                    .try_clone()
                    .map_err(|e| TpError::Tcp(format!("clone control stream failed: {}", e)))?;
                let shared_reader = Arc::clone(&shared);
                let reader_handle = thread::Builder::new()
                    .name("nemochonk-rdma-tcp-reader".into())
                    .spawn(move || tcp_reader_loop(shared_reader, read_stream))
                    .map_err(|e| TpError::Proxy(format!("spawn tcp reader failed: {}", e)))?;
                let shared_writer = Arc::clone(&shared);
                let writer_stream = ctrl;
                let handle = thread::Builder::new()
                    .name("nemochonk-rdma-tcp-proxy".into())
                    .spawn(move || tcp_proxy_loop(shared_writer, writer_stream, reader_handle))
                    .map_err(|e| TpError::Proxy(format!("spawn tcp proxy failed: {}", e)))?;
                Ok(TransportStart {
                    shared,
                    proxy_thread: handle,
                    kind,
                    write_flag_mode: false,
                    tail_flag_mode: false,
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tcp_handshake_and_two_rank_allreduce_mock() {
        struct StopGuard {
            shared: Arc<ProxyShared>,
        }
        impl StopGuard {
            fn shutdown(&self) {
                self.shared.stop.store(true, Ordering::SeqCst);
            }
        }
        impl Drop for StopGuard {
            fn drop(&mut self) {
                self.shared.stop.store(true, Ordering::SeqCst);
            }
        }

        // Find a free loopback port, then let rank0 bind it.
        let probe = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = probe.local_addr().unwrap().port();
        drop(probe);

        let layout = AllocLayout::new(4096);
        let total_u64 = layout.total_bytes / 8;
        let payload_u64 = 512usize; // 4096 bytes

        let mut handles = Vec::new();
        for rank in 0..2u32 {
            let h = thread::spawn(move || {
                let mut buf = vec![0u64; total_u64];
                let base = buf.as_mut_ptr() as *mut u8;
                let start = start_transport(&TransportParams {
                    rank,
                    size: 2,
                    bind_ip: Some(IpAddr::V4(Ipv4Addr::LOCALHOST)),
                    peer_ip: Some(IpAddr::V4(Ipv4Addr::LOCALHOST)),
                    tcp_port: port,
                    ib_device: None,
                    gid_index: None,
                    transport: crate::TpTransport::Tcp,
                    host_base: base,
                    layout,
                })
                .expect("start tcp transport");
                assert_eq!(start.kind, ActualTransport::Tcp);
                let shared = Arc::clone(&start.shared);
                let guard = StopGuard {
                    shared: Arc::clone(&shared),
                };
                let deadline = Instant::now() + Duration::from_secs(20);
                let check_failed = || {
                    if shared.fatal.load(Ordering::Acquire) {
                        let msg = shared
                            .fatal_msg
                            .lock()
                            .ok()
                            .and_then(|g| g.clone())
                            .unwrap_or_else(|| "unknown proxy fatal".into());
                        panic!("rank {} proxy fatal: {}", rank, msg);
                    }
                    if shared.stop.load(Ordering::Acquire) {
                        panic!("rank {} observed proxy stop before peer handoff", rank);
                    }
                };
                let mut gseq = [0u64; GROUPS];
                for iter in 0..60u64 {
                    let g = (iter as usize) % GROUPS;
                    gseq[g] += 1;
                    let seq = gseq[g];
                    let slot = ((seq - 1) as usize) % layout.nslots;
                    let gs = layout.global_slot_offset(g, slot);
                    unsafe {
                        // Simulate the GPU staging local partial into send slot.
                        let send = shared.send_host.add(gs) as *mut u64;
                        for i in 0..payload_u64 {
                            let v = iter * 1000 + (rank as u64) * 100 + i as u64;
                            *send.add(i) = v;
                        }
                        fence(Ordering::SeqCst);
                        shared.store_flag(
                            g,
                            slot,
                            SLOT_LOCAL_READY,
                            (seq << LOCAL_READY_SEQ_SHIFT) | (payload_u64 * 8) as u64,
                            Ordering::Release,
                        );
                    }
                    loop {
                        check_failed();
                        let ready = unsafe {
                            shared.load_flag(g, slot, SLOT_PEER_READY, Ordering::Acquire)
                        };
                        if ready == seq {
                            break;
                        }
                        if Instant::now() > deadline {
                            panic!(
                                "rank {} group {} seq {} timed out waiting peer",
                                rank, g, seq
                            );
                        }
                        std::hint::spin_loop();
                    }
                    unsafe {
                        fence(Ordering::SeqCst);
                        let recv = shared.recv_host.add(gs) as *const u64;
                        for i in 0..payload_u64 {
                            let r = *recv.add(i);
                            let expect = iter * 1000 + ((1 - rank) as u64) * 100 + i as u64;
                            assert_eq!(
                                r, expect,
                                "rank {} iter {} elem {}",
                                rank, iter, i
                            );
                        }
                        shared.store_flag(g, slot, SLOT_CONSUMED, seq, Ordering::Release);
                    }
                }
                // Symmetric end-of-test barrier: wait until the peer has
                // acknowledged consuming our final payload on every group.
                // This mirrors the production collective end barrier and
                // guarantees all data/acks are delivered before socket close.
                for (g, &seq) in gseq.iter().enumerate().take(GROUPS) {
                    let slot = ((seq - 1) as usize) % layout.nslots;
                    loop {
                        check_failed();
                        let done = unsafe {
                            shared.load_flag(g, slot, SLOT_PEER_DONE, Ordering::Acquire)
                        };
                        if done >= seq {
                            break;
                        }
                        if Instant::now() > deadline {
                            panic!(
                                "rank {} group {} seq {} timed out waiting peer done",
                                rank, g, seq
                            );
                        }
                        std::hint::spin_loop();
                    }
                }
                check_failed();
                guard.shutdown();
                let _ = start.proxy_thread.join();
                true
            });
            handles.push(h);
        }
        for h in handles {
            assert!(h.join().unwrap());
        }
    }

    #[test]
    fn hello_roundtrip() {
        let b = encode_hello(1, 0, 1);
        let (rank, req, cap) = decode_hello(&b).unwrap();
        assert_eq!((rank, req, cap), (1, 0, 1));
        let mut bad = b;
        bad[0] ^= 1;
        assert!(decode_hello(&bad).is_err());
    }

    #[test]
    fn rdma_info_roundtrip() {
        let info = RemoteRdmaInfo {
            qpn: 0x1234,
            gid: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 10, 10, 2, 1],
            gid_index: 3,
            mtu: 5,
            rkey: 0xdeadbeef,
            recv_ring_addr: 0x7f00_0000_1000,
            ack_addr: 0x7f00_0000_0fc0,
            slot_stride: 4 * 1024 * 1024,
            ctrl_addr: 0x7f00_0000_0000,
            flags: RDMA_INFO_FLAG_WRITE_FLAG,
        };
        let info2 = RemoteRdmaInfo {
            qpn: 0x5678,
            gid: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 169, 254, 1, 2],
            gid_index: 3,
            mtu: 5,
            rkey: 0xcafebabe,
            recv_ring_addr: 0x7f00_0000_2000,
            ack_addr: 0x7f00_0000_0fc0,
            slot_stride: 4 * 1024 * 1024,
            ctrl_addr: 0x7f00_0000_0000,
            flags: RDMA_INFO_FLAG_WRITE_FLAG,
        };
        let enc = encode_rdma_infos(&[info.clone(), info2.clone()]);
        let dec = decode_rdma_infos(&enc).unwrap();
        assert_eq!(dec.len(), 2);
        assert_eq!(dec[0].qpn, info.qpn);
        assert_eq!(dec[0].gid, info.gid);
        assert_eq!(dec[0].gid_index, info.gid_index);
        assert_eq!(dec[0].mtu, info.mtu);
        assert_eq!(dec[0].rkey, info.rkey);
        assert_eq!(dec[0].recv_ring_addr, info.recv_ring_addr);
        assert_eq!(dec[0].ack_addr, info.ack_addr);
        assert_eq!(dec[0].slot_stride, info.slot_stride);
        assert_eq!(dec[0].ctrl_addr, info.ctrl_addr);
        assert_eq!(dec[0].flags, info.flags);
        assert_eq!(dec[1].qpn, info2.qpn);
        assert_eq!(dec[1].gid, info2.gid);
        assert_eq!(dec[1].rkey, info2.rkey);
        assert_eq!(dec[1].ctrl_addr, info2.ctrl_addr);
        assert_eq!(dec[1].flags, info2.flags);
    }

    #[test]
    fn split_dual_len_is_cacheline_aligned() {
        assert_eq!(split_dual_len(128), 64);
        assert_eq!(split_dual_len(65536), 32768);
        assert_eq!(split_dual_len(65537) % 64, 0);
        assert_eq!(DEFAULT_SINGLE_RAIL_MAX_BYTES, 32 * 1024);
        assert_eq!(DEFAULT_PROXY_SPIN_US, 50_000);
    }

    #[test]
    fn frame_roundtrip() {
        let h = FrameHeader {
            kind: 0,
            group: 1,
            seq: 42,
            len: 4096,
        };
        let b = encode_frame(h);
        assert_eq!(decode_frame(&b).unwrap(), h);
        let mut bad = b;
        bad[0] ^= 0xff;
        assert!(decode_frame(&bad).is_err());
    }

    #[test]
    fn parses_flag_modes() {
        assert_eq!(parse_flag_mode(None), FlagMode::WriteFlag);
        assert_eq!(parse_flag_mode(Some("write_flag")), FlagMode::WriteFlag);
        assert_eq!(parse_flag_mode(Some("tail")), FlagMode::TailFlag);
        assert_eq!(parse_flag_mode(Some("inline_tail")), FlagMode::TailFlag);
        assert_eq!(parse_flag_mode(Some("write_flag_tail")), FlagMode::TailFlag);
        assert_eq!(parse_flag_mode(Some("imm")), FlagMode::Imm);
        assert_eq!(parse_flag_mode(Some("legacy")), FlagMode::Imm);
        assert_eq!(parse_flag_mode(Some("off")), FlagMode::Imm);
    }
}
