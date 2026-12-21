//! Shared control-block layout, allocation layout and statistics helpers.
//!
//! The layout is shared with `csrc/tp_allreduce_sm121a.cu`; keep offsets in
//! sync with the kernel constants.

/// Maximum ring slots per stream group (used for control-block sizing).
pub const NSLOTS_MAX: usize = 16;
/// Two independent stream groups (compute/decode streams).
pub const GROUPS: usize = 2;
pub const BLOCK_THREADS: usize = 512;

/// Ring pinned-memory budget per rank (bytes), including the control block.
/// 160 MiB is ~0.13% of GB10 121 GiB UMA and gives even 8 MiB max_bytes 4 ring
/// slots (enabling in-kernel chunk pipelining and eliminating f_peer_done stalls).
pub const PINNED_BUDGET_BYTES: usize = 160 * 1024 * 1024;
pub const MIN_RING_BUDGET_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_RING_BUDGET_BYTES: usize = 1024 * 1024 * 1024;

/// Parse `PERENCE_TP_RING_BUDGET_MIB` (clamped to `[64 MiB, 1024 MiB]`).
pub fn parse_ring_budget_bytes(raw: Option<&str>) -> usize {
    raw.and_then(|s| s.trim().parse::<usize>().ok())
        .map(|mib| {
            mib.saturating_mul(1024 * 1024)
                .clamp(MIN_RING_BUDGET_BYTES, MAX_RING_BUDGET_BYTES)
        })
        .unwrap_or(PINNED_BUDGET_BYTES)
}

/// Per-stream-group control block: one 64-byte cache line for GPU-owned
/// header fields, followed by 16 slot records (two cache lines each).
pub const GROUP_STRIDE_BYTES: usize = 4096;
pub const GROUP_NSLOTS_OFFSET: usize = 0; // u64: active NSLOTS (written by host)
pub const GROUP_SLOTS_OFFSET: usize = 64;

/// Slot record split into three 64-byte cache lines so GPU-written, rail-0
/// NIC/CPU-written, and rail-1 NIC-written flags never share a cache line
/// (avoids C2C and cross-NIC false sharing).
/// Fits cleanly in GROUP_STRIDE_BYTES: 64 + 16 * 192 = 3136 <= 4096.
pub const SLOT_RECORD_BYTES: usize = 192;
// Line A (offset 0..63): written by GPU.
pub const SLOT_LOCAL_READY: usize = 0; // u64 packed: (seq << 26) | len_bytes
pub const SLOT_CONSUMED: usize = 8; // u64
/// Packed local-ready word: low 26 bits = payload length (supports <64 MiB),
/// upper 38 bits = sequence number.
pub const LOCAL_READY_SEQ_SHIFT: u32 = 26;
pub const LOCAL_READY_LEN_MASK: u64 = (1u64 << LOCAL_READY_SEQ_SHIFT) - 1;
// Line B (offset 64..127): written by rail-0 NIC (write_flag) or CPU proxy (imm/tcp).
pub const SLOT_PEER_READY: usize = 64; // u64 (bit 63 = dual flag in write_flag mode)
pub const SLOT_PEER_DONE: usize = 72; // u64 (imm/tcp mode only)
pub const SLOT_LOCAL_SENT: usize = 80; // u64 (imm/tcp mode only)
// Line C (offset 128..191): written by rail-1 NIC in write_flag dual-rail mode.
pub const SLOT_PEER_READY_R1: usize = 128; // u64: seq

/// High bit of SLOT_PEER_READY in write_flag mode indicating rail 1 also carries
/// the second half of this sequence.
pub const PEER_READY_DUAL_BIT: u64 = 1u64 << 63;
pub const PEER_READY_SEQ_MASK: u64 = !PEER_READY_DUAL_BIT;

/// Device-control mode bitflags stored at dev_ctrl u64 index 5.
pub const DC_MODE_FLAGS_INDEX: usize = 5;
pub const DC_FLAG_PEER_DONE_BARRIER: u64 = 1u64 << 0;
pub const DC_FLAG_WRITE_FLAG_MODE: u64 = 1u64 << 1;
pub const DC_FLAG_IMM_WAIT_LOCAL_SENT: u64 = 1u64 << 2;
/// Single-rail 1-WR embedded trailing 8-byte generation word mode.
pub const DC_FLAG_TAIL_FLAG_MODE: u64 = 1u64 << 3;
/// Minimum payload bytes to activate in-kernel chunk pipelining (dev_ctrl u64 index 6).
/// Live GB10 A/B (#451): 192 KiB beat 512 KiB and 8192 KiB (36.40 GB/s eff at 8 MiB).
pub const DC_PIPE_MIN_BYTES_INDEX: usize = 6;
pub const DEFAULT_PIPE_MIN_BYTES: usize = 192 * 1024;
/// Host-configured single-rail threshold bytes (dev_ctrl u64 index 7).
pub const DC_SINGLE_RAIL_MAX_BYTES_INDEX: usize = 7;

/// High 24-bit non-canonical quiet-NaN tag paired with a 40-bit sequence number
/// for single-WR embedded tail-flag delivery on single-rail transfers.
pub const TAIL_FLAG_MAGIC_VAL: u64 = 0x7FC5_A300_0000_0000;
pub const TAIL_FLAG_SEQ_MASK: u64 = 0x0000_00FF_FFFF_FFFF;

#[inline]
pub const fn tail_flag_pack(seq: u64) -> u64 {
    TAIL_FLAG_MAGIC_VAL | (seq & TAIL_FLAG_SEQ_MASK)
}

#[inline]
pub const fn tail_flag_offset(len: usize) -> usize {
    (len + 7) & !7
}

#[inline]
pub const fn tail_flag_eligible(len: usize, single_rail_max: usize, slot_stride: usize) -> bool {
    len > 0 && len <= single_rail_max && tail_flag_offset(len) + 8 <= slot_stride
}

/// Maximum per-rank payload bytes for `allgather_inline_bytes`.
pub const INLINE_MAX_BYTES: usize = 1024;
/// Default single-rail threshold (bytes): payloads <= 32 KiB ride rail 0 only
/// to avoid 2x doorbells, CQEs, and cross-rail completion jitter on C=1 decode.
pub const DEFAULT_SINGLE_RAIL_MAX_BYTES: usize = 32 * 1024;
/// Default proxy busy-spin duration before yielding (us). 0 means infinite spin.
pub const DEFAULT_PROXY_SPIN_US: u64 = 50_000;

/// Pack a sequence number and dual-rail flag into a `SLOT_PEER_READY` word.
#[inline]
pub const fn rdma_flag_pack(seq: u64, dual: bool) -> u64 {
    (seq & PEER_READY_SEQ_MASK) | if dual { PEER_READY_DUAL_BIT } else { 0 }
}

/// Unpack `(seq, dual)` from a `SLOT_PEER_READY` word.
#[inline]
pub const fn rdma_flag_unpack(word: u64) -> (u64, bool) {
    (word & PEER_READY_SEQ_MASK, (word & PEER_READY_DUAL_BIT) != 0)
}

/// Ack scratch byte (32-bit RDMA write target) lives on its own cache line.
pub const ACK_OFFSET: usize = GROUPS * GROUP_STRIDE_BYTES;
/// Control block total (64-byte aligned, 256-byte aligned for ring start).
pub const CTRL_BYTES: usize = (ACK_OFFSET + 64).div_ceil(256) * 256;

pub fn align_up(v: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    (v + align - 1) & !(align - 1)
}

pub fn group_ctrl_byte_offset(group: usize) -> usize {
    group * GROUP_STRIDE_BYTES
}

pub fn slot_ctrl_byte_offset(group: usize, slot: usize) -> usize {
    group * GROUP_STRIDE_BYTES + GROUP_SLOTS_OFFSET + slot * SLOT_RECORD_BYTES
}

/// Adaptive slot count: ring bytes = 4 * NSLOTS * slot_stride
/// (2 stream groups x 2 rings), kept within the 64 MiB pinned budget.
/// Per-stream in-flight depth is 1 (kernel blocks on peer data + end ack), so a
/// small ring is safe with the explicit credit/ack handshake.
pub fn slots_for_stride(slot_stride: usize) -> usize {
    slots_for_stride_with_budget(slot_stride, PINNED_BUDGET_BYTES)
}

pub fn slots_for_stride_with_budget(slot_stride: usize, budget_bytes: usize) -> usize {
    let budget = budget_bytes.saturating_sub(CTRL_BYTES);
    (budget / (4 * slot_stride.max(256))).clamp(1, NSLOTS_MAX)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllocLayout {
    pub slot_stride: usize,
    pub nslots: usize,
    pub send_offset: usize,
    pub send_bytes: usize,
    pub recv_offset: usize,
    pub recv_bytes: usize,
    pub rq_dummy_offset: usize,
    pub total_bytes: usize,
    pub ack_offset: usize,
}

impl AllocLayout {
    pub fn new(max_bytes: usize) -> Self {
        Self::with_budget(max_bytes, PINNED_BUDGET_BYTES)
    }

    pub fn with_budget(max_bytes: usize, budget_bytes: usize) -> Self {
        let slot_stride = align_up(max_bytes.max(256), 256);
        let nslots = slots_for_stride_with_budget(slot_stride, budget_bytes);
        let ring_bytes = GROUPS * nslots * slot_stride;
        let send_offset = CTRL_BYTES;
        let send_bytes = ring_bytes;
        let recv_offset = send_offset + send_bytes;
        let recv_bytes = ring_bytes;
        let total_bytes = recv_offset + recv_bytes;
        Self {
            slot_stride,
            nslots,
            send_offset,
            send_bytes,
            recv_offset,
            recv_bytes,
            // Posted recv WQE SGEs point into recv slot 0 (RDMA_WRITE_WITH_IMM
            // does not consume the RQ scatter list for payload).
            rq_dummy_offset: recv_offset,
            total_bytes,
            ack_offset: ACK_OFFSET,
        }
    }

    pub fn global_slot_offset(&self, group: usize, slot: usize) -> usize {
        (group * self.nslots + slot) * self.slot_stride
    }
}

/// Host enqueue-latency histogram (log2 microsecond buckets).
pub struct StatsInner {
    pub allreduces: std::sync::atomic::AtomicU64,
    pub allgathers: std::sync::atomic::AtomicU64,
    pub bytes: std::sync::atomic::AtomicU64,
    pub hist: [std::sync::atomic::AtomicU64; 32],
    pub max_enqueue_ns: std::sync::atomic::AtomicU64,
}

impl Default for StatsInner {
    fn default() -> Self {
        Self {
            allreduces: std::sync::atomic::AtomicU64::new(0),
            allgathers: std::sync::atomic::AtomicU64::new(0),
            bytes: std::sync::atomic::AtomicU64::new(0),
            hist: std::array::from_fn(|_| std::sync::atomic::AtomicU64::new(0)),
            max_enqueue_ns: std::sync::atomic::AtomicU64::new(0),
        }
    }
}

pub fn hist_bucket_us(us: u64) -> usize {
    if us == 0 {
        0
    } else {
        let b = 64 - us.leading_zeros() as usize; // floor(log2(us)) + 1
        b.min(31)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_is_aligned_and_disjoint() {
        let l = AllocLayout::new(4 * 1024 * 1024);
        assert_eq!(l.slot_stride, 4 * 1024 * 1024);
        assert_eq!(l.nslots, 9);
        assert!(l.total_bytes <= PINNED_BUDGET_BYTES);
        assert_eq!(l.send_offset, CTRL_BYTES);
        assert_eq!(l.recv_offset, l.send_offset + l.send_bytes);
        assert_eq!(l.send_bytes, GROUPS * l.nslots * l.slot_stride);
        assert_eq!(l.total_bytes, l.send_offset + 2 * l.send_bytes);
        assert!(l.ack_offset + 4 <= CTRL_BYTES);
        assert_eq!(l.total_bytes % 256, 0);
        let odd = AllocLayout::new(1000);
        assert_eq!(odd.slot_stride, 1024);
        assert_eq!(odd.nslots, NSLOTS_MAX);
        assert!(odd.total_bytes <= PINNED_BUDGET_BYTES);
    }

    #[test]
    fn adaptive_slots_stay_in_budget_up_to_8mib() {
        let mut max = 256usize;
        while max <= 8 * 1024 * 1024 {
            let l = AllocLayout::new(max);
            assert!(
                l.total_bytes <= PINNED_BUDGET_BYTES,
                "max={} total={} slots={}",
                max,
                l.total_bytes,
                l.nslots
            );
            assert!((1..=NSLOTS_MAX).contains(&l.nslots));
            max *= 2;
        }
        assert_eq!(AllocLayout::new(512 * 1024).nslots, NSLOTS_MAX);
        assert_eq!(AllocLayout::new(2 * 1024 * 1024).nslots, NSLOTS_MAX);
        assert_eq!(AllocLayout::new(8 * 1024 * 1024).nslots, 4);
        assert_eq!(AllocLayout::new(786432).nslots, NSLOTS_MAX);
    }

    #[test]
    fn flag_pack_roundtrip_and_cacheline_isolation() {
        assert_eq!(rdma_flag_unpack(rdma_flag_pack(1, false)), (1, false));
        assert_eq!(rdma_flag_unpack(rdma_flag_pack(42, true)), (42, true));
        assert_eq!(
            rdma_flag_unpack(rdma_flag_pack(PEER_READY_SEQ_MASK, true)),
            (PEER_READY_SEQ_MASK, true)
        );
        assert_eq!(SLOT_LOCAL_READY / 64, 0);
        assert_eq!(SLOT_CONSUMED / 64, 0);
        assert_eq!(SLOT_PEER_READY / 64, 1);
        assert_eq!(SLOT_PEER_DONE / 64, 1);
        assert_eq!(SLOT_LOCAL_SENT / 64, 1);
        assert_eq!(SLOT_PEER_READY_R1 / 64, 2);
        assert_eq!(SLOT_RECORD_BYTES, 192);
        const {
            assert!(GROUP_SLOTS_OFFSET + NSLOTS_MAX * SLOT_RECORD_BYTES <= GROUP_STRIDE_BYTES);
        }
    }

    #[test]
    fn slot_offsets_fit_control() {
        let last = slot_ctrl_byte_offset(GROUPS - 1, NSLOTS_MAX - 1) + SLOT_RECORD_BYTES;
        assert!(last <= ACK_OFFSET);
        assert_eq!(group_ctrl_byte_offset(0), 0);
        assert_eq!(group_ctrl_byte_offset(1), GROUP_STRIDE_BYTES);
    }

    #[test]
    fn histogram_buckets() {
        assert_eq!(hist_bucket_us(0), 0);
        assert_eq!(hist_bucket_us(1), 1);
        assert_eq!(hist_bucket_us(7), 3);
        assert_eq!(hist_bucket_us(8), 4);
        assert_eq!(hist_bucket_us(u64::MAX), 31);
    }

    #[test]
    fn tail_flag_and_ring_budget_helpers() {
        assert_eq!(DC_FLAG_TAIL_FLAG_MODE, 1u64 << 3);
        assert_eq!(DC_SINGLE_RAIL_MAX_BYTES_INDEX, 7);
        assert_eq!(tail_flag_pack(1), TAIL_FLAG_MAGIC_VAL | 1);
        assert_eq!(
            tail_flag_pack(TAIL_FLAG_SEQ_MASK + 5),
            TAIL_FLAG_MAGIC_VAL | 4
        );
        assert_ne!(tail_flag_pack(1), 1);
        assert_eq!(tail_flag_offset(6144), 6144);
        assert_eq!(tail_flag_offset(100), 104);
        assert_eq!(tail_flag_offset(1), 8);
        assert!(tail_flag_eligible(6144, 32 * 1024, 8192));
        assert!(!tail_flag_eligible(0, 32 * 1024, 8192));
        assert!(!tail_flag_eligible(32 * 1024 + 1, 32 * 1024, 64 * 1024));
        assert!(!tail_flag_eligible(6144, 32 * 1024, 6144));
        assert!(tail_flag_eligible(32 * 1024, 32 * 1024, 64 * 1024));
        assert_eq!(parse_ring_budget_bytes(None), PINNED_BUDGET_BYTES);
        assert_eq!(parse_ring_budget_bytes(Some("288")), 288 * 1024 * 1024);
        assert_eq!(parse_ring_budget_bytes(Some("16")), 64 * 1024 * 1024);
        assert_eq!(parse_ring_budget_bytes(Some("4096")), 1024 * 1024 * 1024);
        let l8 = AllocLayout::with_budget(8 * 1024 * 1024, 288 * 1024 * 1024);
        assert_eq!(l8.nslots, 8);
        assert!(l8.total_bytes <= 288 * 1024 * 1024);
        let l16 = AllocLayout::with_budget(8 * 1024 * 1024, 544 * 1024 * 1024);
        assert_eq!(l16.nslots, 16);
        assert!(l16.total_bytes <= 544 * 1024 * 1024);
    }
}
