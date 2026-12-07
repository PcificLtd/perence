//! Pre-packed 2 MiB-aligned flat weight image (`.q4bin`) with parallel `O_DIRECT` NVMe
//! streaming and zero-copy GB10 ATS `mmap` loading.
//!
//! Layout on disk:
//! ```text
//! [0..8)                  : magic "Q4BIN001"
//! [8..16)                 : u64 LE header JSON byte length
//! [16..16+header_len)     : FlatImageHeader JSON (tensor names, offsets, shapes, dtypes, checksum)
//! [16+header_len..2 MiB)  : zero padding to 2 MiB (`FLAT_DATA_ALIGN`)
//! [2 MiB..2 MiB+data_len) : 256-byte aligned packed tensors, padded to 4 KiB for `O_DIRECT`
//! ```

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, mpsc};
use std::time::Instant;

use memmap2::Mmap;
use serde::{Deserialize, Serialize};

use crate::WeightsError;
use crate::hugepages::{HUGE_PAGE_SIZE, advise_hugepages};

/// Magic bytes identifying a version-1 flat weight image.
pub const FLAT_IMAGE_MAGIC: [u8; 8] = *b"Q4BIN001";
/// Every tensor inside the payload starts on a 256-byte boundary (CUDA + cuBLASLt + uint4 aligned).
pub const FLAT_TENSOR_ALIGN: usize = 256;
/// Payload starts on a 2 MiB boundary (`O_DIRECT` 4 KiB aligned + Linux 2 MiB transparent hugepages).
pub const FLAT_DATA_ALIGN: usize = HUGE_PAGE_SIZE;
/// `O_DIRECT` requires buffer size and file offsets to be multiples of the 4 KiB block size.
pub const DIRECT_IO_BLOCK_SIZE: usize = 4096;
/// Default per-`pread` / sequential `read` chunk size (`16 MiB`) to keep NVMe PCIe Gen4 and
/// MooseFS kernel read-ahead queues saturated.
const DIRECT_CHUNK_BYTES: usize = 16 * 1024 * 1024;
/// Trailing page-cache eviction window (`64 MiB`) for sequential network-volume streaming so
/// kernel read-ahead stays active ahead of the cursor while dead `.q4bin` pages are immediately
/// dropped behind it instead of stealing 22 GB of DDR5 RAM from Engram.
const SEQUENTIAL_DROP_TRAILING_BYTES: usize = 64 * 1024 * 1024;
/// Network-filesystem chunk size (`8 MiB`): one whole-chunk `pread` per reader, each through its
/// own file descriptor. Overridden by `QWEN4_Q4BIN_CHUNK_MIB`.
const NETWORK_CHUNK_BYTES: usize = 8 * 1024 * 1024;
/// Network-filesystem pinned ring depth (`12` slots x 8 MiB = `96 MiB`): 8 slots being filled by
/// readers plus 4 queued for or inside the GPU copy. Overridden by `QWEN4_Q4BIN_SLOTS`.
const NETWORK_RING_SLOTS: usize = 12;
/// `POSIX_FADV_WILLNEED` lookahead past the furthest claimed chunk, in chunks (`2 x 8 MiB`).
const NETWORK_WILLNEED_LOOKAHEAD_CHUNKS: usize = 2;

/// Concurrent `pread` readers on network filesystems (FUSE / NFS / Cloud Network Volume).
pub const NETWORK_PARALLEL_READERS: usize = 16;

/// RAM that must stay free beyond a whole `.q4bin` before its page cache is kept warm (`32 GiB`).
const PAGE_CACHE_KEEP_HEADROOM_BYTES: u64 = 32 << 30;

/// Whether network streaming should `POSIX_FADV_DONTNEED` the `.q4bin` pages it has consumed.
///
/// `env_override` is `QWEN4_Q4BIN_EVICT_PAGE_CACHE`: `1`/`true` always evicts, `0`/`false` never
/// does. Otherwise the pages are kept only when `MemAvailable` covers the whole file plus
/// [`PAGE_CACHE_KEEP_HEADROOM_BYTES`], so a large-RAM pod's next boot reads the image from page
/// cache instead of the network volume. Tight or unknown memory (GB10 unified memory, non-Linux)
/// keeps evicting so dead weight pages never crowd out the engine.
pub fn should_evict_q4bin_page_cache(
    file_bytes: u64,
    mem_available_bytes: Option<u64>,
    env_override: Option<&str>,
) -> bool {
    should_evict_q4bin_page_cache_for_host(file_bytes, mem_available_bytes, false, env_override)
}

/// Host-aware page-cache eviction policy for `.q4bin` reads.
///
/// On unified-memory (UMA) systems such as GB10 (128 GiB shared CPU+GPU RAM), OS page cache and
/// GPU weights compete for the exact same physical RAM pool, so leaving a 22 GiB `.q4bin` in page
/// cache double-buffers the entire model. UMA therefore always evicts unless explicitly disabled
/// via `QWEN4_Q4BIN_EVICT_PAGE_CACHE=0|false`.
pub fn should_evict_q4bin_page_cache_for_host(
    file_bytes: u64,
    mem_available_bytes: Option<u64>,
    unified_memory: bool,
    env_override: Option<&str>,
) -> bool {
    match env_override.map(str::trim) {
        Some("1" | "true") => return true,
        Some("0" | "false") => return false,
        _ => {}
    }
    if unified_memory {
        return true;
    }
    !mem_available_bytes
        .is_some_and(|avail| avail >= file_bytes.saturating_add(PAGE_CACHE_KEEP_HEADROOM_BYTES))
}

/// Parses the `MemAvailable:` line of Linux `/proc/meminfo` (reported in `kB`) into bytes.
pub fn parse_proc_meminfo_available_bytes(meminfo: &str) -> Option<u64> {
    let rest = meminfo
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))?;
    let mut fields = rest.split_whitespace();
    let kib: u64 = fields.next()?.parse().ok()?;
    match fields.next() {
        Some("kB") => kib.checked_mul(1024),
        _ => None,
    }
}

#[cfg(target_os = "linux")]
fn mem_available_bytes() -> Option<u64> {
    parse_proc_meminfo_available_bytes(&std::fs::read_to_string("/proc/meminfo").ok()?)
}

#[cfg(not(target_os = "linux"))]
fn mem_available_bytes() -> Option<u64> {
    None
}

/// Concurrent `O_DIRECT` readers on local NVMe.
pub const NVME_PARALLEL_READERS: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FlatDType {
    Bf16,
    F32,
    Fp8E4M3,
    Nvfp4Packed,
    U8,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlatTensorMeta {
    pub name: String,
    pub offset: u64,
    pub len: u64,
    pub shape: Vec<usize>,
    pub dtype: FlatDType,
    pub tensor_scale: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlatImageHeader {
    pub version: u32,
    pub precision: String,
    pub data_offset: u64,
    pub data_len: u64,
    pub checksum_fnv1a64: u64,
    pub tensors: Vec<FlatTensorMeta>,
}

/// Telemetry returned by flat-image load routines.
#[derive(Debug, Clone)]
pub struct FlatLoadStats {
    pub mode: &'static str,
    pub bytes_loaded: usize,
    pub elapsed_ms: f64,
    pub gb_per_sec: f64,
    pub used_o_direct: bool,
    pub threads: usize,
}

/// Configuration knobs for loading or streaming a `.q4bin` flat weight image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlatLoadOptions {
    pub threads: usize,
    pub use_o_direct: bool,
    pub verify_checksum: bool,
}

impl Default for FlatLoadOptions {
    fn default() -> Self {
        Self {
            threads: 16,
            use_o_direct: true,
            verify_checksum: true,
        }
    }
}

/// High-level `.q4bin` I/O mode selecting between automatic filesystem detection, local NVMe
/// `O_DIRECT`, warm page cache, and MooseFS / network-volume single-stream sequential reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlatLoadMode {
    /// Automatically inspects the target filesystem (`statfs` on Linux) to pick [`Self::Direct`]
    /// on local NVMe (`ext4`, `xfs`, `tmpfs`, `overlayfs`, `btrfs`), [`Self::Network`] on network
    /// or FUSE filesystems (`fuse`/MooseFS, `nfs`, `smb2`, `ceph`, `lustre`, `9p`), and
    /// [`Self::Warm`] otherwise.
    Auto,
    /// Parallel `O_DIRECT` `pread` workers for local NVMe SSDs.
    Direct,
    /// Parallel buffered page-cache / warm-RAM reads.
    Warm,
    /// In-order `16 MiB` chunks split across parallel `pread` readers (`POSIX_FADV_SEQUENTIAL` +
    /// trailing `DONTNEED`)
    /// for network filesystems such as MooseFS / Cloud Network Volumes.
    Network,
}

impl FlatLoadMode {
    /// Parses a CLI / env mode string (`"auto"`, `"direct"`, `"warm"`, `"network"` / `"moosefs"` /
    /// `"sequential"`).
    pub fn parse_mode(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "direct" | "o_direct" | "nvme" => Some(Self::Direct),
            "warm" | "buffered" | "ram" => Some(Self::Warm),
            "network" | "moosefs" | "sequential" | "seq" => Some(Self::Network),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Direct => "direct",
            Self::Warm => "warm",
            Self::Network => "network",
        }
    }

    /// Resolves [`Self::Auto`] dynamically from the filesystem backing `path`, while preserving
    /// explicit [`Self::Direct`], [`Self::Warm`], and [`Self::Network`] choices unchanged.
    pub fn resolve(self, path: &Path) -> Self {
        match self {
            Self::Auto => detect_flat_load_mode(path),
            explicit => explicit,
        }
    }
}

/// Classifies a Linux `statfs::f_type` filesystem magic number into the optimal [`FlatLoadMode`].
///
/// - Fast local NVMe / RAM filesystems (`EXT4`, `XFS`, `TMPFS`, `OVERLAYFS`, `BTRFS`) select
///   [`FlatLoadMode::Direct`] (16-thread `O_DIRECT` parallel `pread` -> 30+ GB/s on local NVMe).
/// - Network / FUSE filesystems (`FUSE`/MooseFS, `NFS`, `SMB2`, `CEPH`, `LUSTRE`, `9P`) select
///   [`FlatLoadMode::Network`] (single sequential `16 MiB` `read()` stream -> 3.7+ GB/s on MooseFS).
/// - Unknown filesystems fall back safely to [`FlatLoadMode::Warm`].
pub fn classify_linux_fs_magic(f_type: i64) -> FlatLoadMode {
    const EXT4_SUPER_MAGIC: i64 = 0xef53;
    const XFS_SUPER_MAGIC: i64 = 0x5846_5342;
    const TMPFS_MAGIC: i64 = 0x0102_1994;
    const OVERLAYFS_SUPER_MAGIC: i64 = 0x794c_7630;
    const BTRFS_SUPER_MAGIC: i64 = 0x9123_683e;

    const FUSE_SUPER_MAGIC: i64 = 0x6573_5546;
    const NFS_SUPER_MAGIC: i64 = 0x6969;
    const SMB2_SUPER_MAGIC: i64 = 0xfe53_4d42;
    const CEPH_SUPER_MAGIC: i64 = 0x00c3_6400;
    const LUSTRE_SUPER_MAGIC: i64 = 0x0bd0_0bd0;
    const PLAN9_MAGIC: i64 = 0x0102_1997;

    match f_type {
        EXT4_SUPER_MAGIC
        | XFS_SUPER_MAGIC
        | OVERLAYFS_SUPER_MAGIC
        | BTRFS_SUPER_MAGIC => FlatLoadMode::Direct,
        TMPFS_MAGIC => FlatLoadMode::Warm,
        FUSE_SUPER_MAGIC
        | NFS_SUPER_MAGIC
        | SMB2_SUPER_MAGIC
        | CEPH_SUPER_MAGIC
        | LUSTRE_SUPER_MAGIC
        | PLAN9_MAGIC => FlatLoadMode::Network,
        _ => FlatLoadMode::Warm,
    }
}

/// Human-readable name for a Linux `statfs::f_type` magic number (`"unknown"` when unmapped).
pub fn linux_fs_magic_name(f_type: i64) -> &'static str {
    match f_type {
        0xef53 => "ext4",
        0x5846_5342 => "xfs",
        0x0102_1994 => "tmpfs",
        0x794c_7630 => "overlayfs",
        0x9123_683e => "btrfs",
        0x6573_5546 => "fuse",
        0x6969 => "nfs",
        0xfe53_4d42 => "smb2",
        0x00c3_6400 => "ceph",
        0x0bd0_0bd0 => "lustre",
        0x0102_1997 => "9p",
        _ => "unknown",
    }
}

/// Result of probing the filesystem behind a `.q4bin` path: the raw `statfs::f_type` magic (so
/// Cloud Cached Models vs Network Volume mounts can be told apart from logs), its name, and the
/// [`FlatLoadMode`] auto-detection picks for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlatFsProbe {
    pub f_type: Option<i64>,
    pub fs_name: &'static str,
    pub mode: FlatLoadMode,
}

impl FlatFsProbe {
    /// One-line diagnostic, e.g. `statfs f_type=0x65735546 (fuse) -> network`.
    pub fn describe(&self) -> String {
        match self.f_type {
            Some(magic) => format!(
                "statfs f_type={magic:#x} ({}) -> {}",
                self.fs_name,
                self.mode.as_str()
            ),
            None => format!("statfs f_type=unavailable -> {}", self.mode.as_str()),
        }
    }
}

/// Probes the filesystem backing `path` without logging.
///
/// On Linux, queries `libc::statfs` on `path` (falling back to `path.parent()` if `path` does not
/// exist yet) and classifies `f_type` via [`classify_linux_fs_magic`]. On non-Linux hosts (macOS
/// development), reports no magic and [`FlatLoadMode::Warm`].
pub fn probe_flat_filesystem(path: &Path) -> FlatFsProbe {
    let f_type = statfs_magic_with_parent(path);
    FlatFsProbe {
        f_type,
        fs_name: f_type.map_or("unavailable", linux_fs_magic_name),
        mode: f_type.map_or(FlatLoadMode::Warm, classify_linux_fs_magic),
    }
}

/// Detects the optimal [`FlatLoadMode`] for `path` via [`probe_flat_filesystem`], logging the
/// exact `statfs` magic number at `info` level.
pub fn detect_flat_load_mode(path: &Path) -> FlatLoadMode {
    let probe = probe_flat_filesystem(path);
    tracing::info!(path = %path.display(), probe = %probe.describe(), "flat image filesystem probe");
    probe.mode
}

fn statfs_magic_with_parent(path: &Path) -> Option<i64> {
    #[cfg(target_os = "linux")]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;

        fn statfs_magic(p: &Path) -> Option<i64> {
            let c_path = CString::new(p.as_os_str().as_bytes()).ok()?;
            let mut st: libc::statfs = unsafe { std::mem::zeroed() };
            // SAFETY: `c_path` is a valid NUL-terminated path and `st` is valid writable storage.
            let rc = unsafe { libc::statfs(c_path.as_ptr(), &mut st) };
            if rc == 0 {
                Some(st.f_type as i64)
            } else {
                None
            }
        }

        if let Some(magic) = statfs_magic(path) {
            return Some(magic);
        }
        path.parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .and_then(statfs_magic)
    }

    #[cfg(not(target_os = "linux"))]
    {
        let _ = path;
        None
    }
}

/// Extended streaming configuration for `.q4bin` pipelines, adding MooseFS sequential read-ahead,
/// trailing page-cache eviction, and automatic filesystem-based mode detection controls on top of
/// [`FlatLoadOptions`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlatStreamOptions {
    pub threads: usize,
    pub use_o_direct: bool,
    pub verify_checksum: bool,
    pub sequential_read: bool,
    pub drop_page_cache_after_chunk: bool,
    pub chunk_bytes: usize,
    pub auto_detect: bool,
    /// Persistent `pread` worker threads for the network-filesystem path. Each worker reads whole
    /// chunks into free ring slots and hands them to the consumer in completion order.
    pub parallel_readers: usize,
    /// Set on unified-memory (UMA) hosts so buffered/network `.q4bin` reads always evict page
    /// cache instead of double-buffering 22 GiB of weights in shared physical RAM.
    pub unified_memory: bool,
}

impl Default for FlatStreamOptions {
    fn default() -> Self {
        Self {
            threads: 16,
            use_o_direct: true,
            verify_checksum: true,
            sequential_read: false,
            drop_page_cache_after_chunk: false,
            chunk_bytes: DIRECT_CHUNK_BYTES,
            auto_detect: false,
            parallel_readers: NVME_PARALLEL_READERS,
            unified_memory: false,
        }
    }
}

impl FlatStreamOptions {
    /// Marks options for a unified-memory host, forcing `.q4bin` page-cache eviction on buffered
    /// and network reads unless explicitly overridden by `QWEN4_Q4BIN_EVICT_PAGE_CACHE=0`.
    pub fn with_unified_memory(mut self, unified_memory: bool) -> Self {
        self.unified_memory = unified_memory;
        if unified_memory {
            self.drop_page_cache_after_chunk = true;
        }
        self
    }

    /// Local NVMe serverless preset: 16 `O_DIRECT` reader threads, checksum verification disabled.
    pub fn fast_serverless() -> Self {
        Self {
            threads: 16,
            use_o_direct: true,
            verify_checksum: false,
            sequential_read: false,
            drop_page_cache_after_chunk: false,
            chunk_bytes: DIRECT_CHUNK_BYTES,
            auto_detect: false,
            parallel_readers: NVME_PARALLEL_READERS,
            unified_memory: false,
        }
    }

    /// Network-volume (MooseFS / Cloud EUR-NO-1) preset: [`NETWORK_PARALLEL_READERS`] persistent
    /// readers pulling `8 MiB` chunks through a 12-slot (`96 MiB`) ring and delivering them out of
    /// order (see [`NetworkRingPlan`]), with `POSIX_FADV_SEQUENTIAL`, bounded `WILLNEED` lookahead
    /// and 64 MiB trailing `POSIX_FADV_DONTNEED` eviction so 22 GB of DDR5 page cache is not leaked.
    pub fn network_volume() -> Self {
        Self {
            threads: 2,
            use_o_direct: false,
            verify_checksum: false,
            sequential_read: true,
            drop_page_cache_after_chunk: true,
            chunk_bytes: NETWORK_CHUNK_BYTES,
            auto_detect: false,
            parallel_readers: NETWORK_PARALLEL_READERS,
            unified_memory: false,
        }
    }

    /// Builds streaming options from a [`FlatLoadMode`] and `verify_checksum` flag.
    ///
    /// When `mode == FlatLoadMode::Auto`, sets `auto_detect = true` so callers (including
    /// [`stream_flat_payload_pipelined`]) automatically resolve the concrete local-NVMe vs
    /// network-FS streaming strategy from the target file path via [`Self::resolve_for_path`].
    pub fn for_mode(mode: FlatLoadMode, verify_checksum: bool) -> Self {
        match mode {
            FlatLoadMode::Auto => Self {
                threads: 16,
                use_o_direct: true,
                verify_checksum,
                sequential_read: false,
                drop_page_cache_after_chunk: false,
                chunk_bytes: DIRECT_CHUNK_BYTES,
                auto_detect: true,
                parallel_readers: NVME_PARALLEL_READERS,
                unified_memory: false,
            },
            FlatLoadMode::Direct => Self {
                threads: 16,
                use_o_direct: true,
                verify_checksum,
                sequential_read: false,
                drop_page_cache_after_chunk: false,
                chunk_bytes: DIRECT_CHUNK_BYTES,
                auto_detect: false,
                parallel_readers: NVME_PARALLEL_READERS,
                unified_memory: false,
            },
            FlatLoadMode::Warm => Self {
                threads: 16,
                use_o_direct: false,
                verify_checksum,
                sequential_read: false,
                drop_page_cache_after_chunk: false,
                chunk_bytes: DIRECT_CHUNK_BYTES,
                auto_detect: false,
                parallel_readers: NVME_PARALLEL_READERS,
                unified_memory: false,
            },
            FlatLoadMode::Network => Self {
                verify_checksum,
                ..Self::network_volume()
            },
        }
    }

    /// Builds concrete streaming options by resolving `mode` against `path`'s filesystem.
    pub fn for_mode_and_path(mode: FlatLoadMode, path: &Path, verify_checksum: bool) -> Self {
        Self::for_mode(mode.resolve(path), verify_checksum)
    }

    /// Resolves an `auto_detect` preset against `path`'s underlying filesystem, leaving explicit
    /// presets untouched.
    pub fn resolve_for_path(self, path: &Path) -> Self {
        if !self.auto_detect {
            return self;
        }
        self.resolve_against(detect_flat_load_mode(path))
    }

    /// Builds the concrete preset for `mode`, carrying `chunk_bytes` over only when the caller
    /// changed it from the Auto default (so Auto on a network volume gets the 8 MiB network chunk).
    fn resolve_against(self, mode: FlatLoadMode) -> Self {
        let mut resolved = Self::for_mode(mode, self.verify_checksum);
        if self.chunk_bytes != DIRECT_CHUNK_BYTES {
            resolved.chunk_bytes = self.chunk_bytes;
        }
        if self.unified_memory {
            resolved.unified_memory = true;
            resolved.drop_page_cache_after_chunk = true;
        }
        resolved
    }
}

/// Resolved reader / chunk / ring geometry for [`stream_flat_payload_sequential_pipelined`].
///
/// Pinned staging memory is bounded at `ring_slots * chunk_bytes` (`96 MiB` by default). Callers
/// that pre-allocate one pinned ring for `alloc_buf` should size it from this plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NetworkRingPlan {
    /// Persistent reader threads (`QWEN4_Q4BIN_READERS`, default `options.parallel_readers`).
    pub readers: usize,
    /// Bytes per chunk, 4 KiB aligned (`QWEN4_Q4BIN_CHUNK_MIB`, default `options.chunk_bytes`).
    pub chunk_bytes: usize,
    /// Pinned staging slots, never more than the chunk count (`QWEN4_Q4BIN_SLOTS`, default `12`).
    pub ring_slots: usize,
    /// Linux `POSIX_FADV_WILLNEED` lookahead (`QWEN4_Q4BIN_FADVISE_WILLNEED`, default on).
    pub fadvise_willneed: bool,
}

impl NetworkRingPlan {
    /// Resolves the plan for a `data_len`-byte payload from `options` and the process environment.
    pub fn resolve(data_len: usize, options: &FlatStreamOptions) -> Self {
        Self::resolve_with(data_len, options, |key| std::env::var(key).ok())
    }

    fn resolve_with(
        data_len: usize,
        options: &FlatStreamOptions,
        env: impl Fn(&str) -> Option<String>,
    ) -> Self {
        let env_usize = |key: &str| env(key).and_then(|v| v.trim().parse::<usize>().ok());
        let readers = env_usize("QWEN4_Q4BIN_READERS")
            .unwrap_or(options.parallel_readers)
            .clamp(1, 64);
        let chunk_bytes = env_usize("QWEN4_Q4BIN_CHUNK_MIB")
            .map(|mib| mib.clamp(1, 256) * 1024 * 1024)
            .unwrap_or(options.chunk_bytes)
            .max(DIRECT_IO_BLOCK_SIZE)
            .div_ceil(DIRECT_IO_BLOCK_SIZE)
            * DIRECT_IO_BLOCK_SIZE;
        let ring_slots = env_usize("QWEN4_Q4BIN_SLOTS")
            .unwrap_or(NETWORK_RING_SLOTS)
            .clamp(1, 64)
            .min(data_len.div_ceil(chunk_bytes).max(1));
        let fadvise_willneed = !matches!(
            env("QWEN4_Q4BIN_FADVISE_WILLNEED").as_deref().map(str::trim),
            Some("0" | "false" | "off")
        );
        Self {
            readers,
            chunk_bytes,
            ring_slots,
            fadvise_willneed,
        }
    }

    /// Upper bound on pinned staging memory (`ring_slots * chunk_bytes`).
    pub fn pinned_bytes(&self) -> usize {
        self.ring_slots * self.chunk_bytes
    }
}

impl From<FlatLoadOptions> for FlatStreamOptions {
    fn from(opts: FlatLoadOptions) -> Self {
        Self {
            threads: opts.threads,
            use_o_direct: opts.use_o_direct,
            verify_checksum: opts.verify_checksum,
            sequential_read: false,
            drop_page_cache_after_chunk: false,
            chunk_bytes: DIRECT_CHUNK_BYTES,
            auto_detect: false,
            parallel_readers: opts.threads,
            unified_memory: false,
        }
    }
}

impl FlatLoadOptions {
    /// Fast serverless boot profile for immutable cached `.q4bin` images: 16 `O_DIRECT` reader
    /// threads with CPU FNV-1a checksum verification disabled to eliminate the 1 to 2 second
    /// post-load CPU scan across 21.5 GiB.
    pub fn fast_serverless() -> Self {
        Self {
            threads: 16,
            use_o_direct: true,
            verify_checksum: false,
        }
    }

    /// MooseFS / network-volume streaming preset (`sequential_read: true`, `use_o_direct: false`,
    /// `verify_checksum: false`, `drop_page_cache_after_chunk: true`, `chunk_bytes: 16 MiB`,
    /// `threads: 2`).
    pub fn network_volume() -> FlatStreamOptions {
        FlatStreamOptions::network_volume()
    }

    /// Converts into [`FlatStreamOptions`] with default non-sequential local-NVMe settings.
    pub fn to_stream_options(self) -> FlatStreamOptions {
        FlatStreamOptions::from(self)
    }
}

/// Zero-on-demand, 2 MiB-aligned anonymous `mmap` buffer (`MADV_HUGEPAGE` on Linux).
///
/// Unlike `alloc_zeroed` with >16-byte alignment (which calls `posix_memalign` + single-threaded
/// `memset`), POSIX `mmap(MAP_PRIVATE | MAP_ANONYMOUS)` returns in ~20 microseconds for 24 GiB
/// and faults 2 MiB transparent huge pages in parallel as worker threads write to disjoint slices.
#[derive(Debug)]
pub struct MmapHugeAnon {
    raw_ptr: NonNull<u8>,
    raw_len: usize,
    aligned_ptr: NonNull<u8>,
    len: usize,
}

// SAFETY: `MmapHugeAnon` uniquely owns its anonymous mapping and exposes immutable/mutable slices
// strictly following Rust's borrowing rules.
unsafe impl Send for MmapHugeAnon {}
// SAFETY: Shared references only allow read-only access.
unsafe impl Sync for MmapHugeAnon {}

impl MmapHugeAnon {
    /// Allocates `len` bytes aligned to `FLAT_DATA_ALIGN` (2 MiB) backed by POSIX anonymous mmap.
    pub fn new(len: usize) -> Result<Self, WeightsError> {
        let padded = len
            .max(DIRECT_IO_BLOCK_SIZE)
            .div_ceil(DIRECT_IO_BLOCK_SIZE)
            .checked_mul(DIRECT_IO_BLOCK_SIZE)
            .ok_or_else(|| {
                WeightsError::InvalidHugePageAllocation(format!(
                    "flat image size overflow for {len} bytes"
                ))
            })?;
        // Over-allocate by 2 MiB so we can carve an exact 2 MiB-aligned region without remapping.
        let raw_len = padded.checked_add(FLAT_DATA_ALIGN).ok_or_else(|| {
            WeightsError::InvalidHugePageAllocation("flat image over-allocation overflow".into())
        })?;

        // SAFETY: Standard POSIX anonymous private mapping; guaranteed zero-initialized on demand.
        let mapped = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                raw_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if mapped == libc::MAP_FAILED || mapped.is_null() {
            let errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(-1);
            return Err(WeightsError::SyscallFailed {
                op: "mmap(MAP_ANONYMOUS)",
                errno,
            });
        }

        let raw_addr = mapped as usize;
        let aligned_addr = raw_addr.div_ceil(FLAT_DATA_ALIGN) * FLAT_DATA_ALIGN;
        let aligned_ptr = NonNull::new(aligned_addr as *mut u8)
            .expect("aligned address inside valid mmap is non-null");
        let raw_ptr = NonNull::new(mapped.cast::<u8>()).expect("mmap succeeded");

        // Advise 2 MiB transparent huge pages on the exact aligned region (best-effort on Linux).
        let _ = advise_hugepages(aligned_ptr.as_ptr(), padded);

        Ok(Self {
            raw_ptr,
            raw_len,
            aligned_ptr,
            len: padded,
        })
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.aligned_ptr.as_ptr()
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.aligned_ptr.as_ptr()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `[aligned_ptr, aligned_ptr + len)` lies strictly inside the valid `mmap`.
        unsafe { std::slice::from_raw_parts(self.aligned_ptr.as_ptr(), self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: Unique `&mut self` guarantees exclusive access to the valid mapping.
        unsafe { std::slice::from_raw_parts_mut(self.aligned_ptr.as_ptr(), self.len) }
    }
}

impl AsRef<[u8]> for MmapHugeAnon {
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl AsMut<[u8]> for MmapHugeAnon {
    fn as_mut(&mut self) -> &mut [u8] {
        self.as_mut_slice()
    }
}

impl Drop for MmapHugeAnon {
    fn drop(&mut self) {
        // SAFETY: `raw_ptr` and `raw_len` came directly from `libc::mmap` above.
        unsafe {
            let _ = libc::munmap(self.raw_ptr.as_ptr().cast::<libc::c_void>(), self.raw_len);
        }
    }
}

/// Computes deterministic 256-byte aligned offsets before allocating the single flat buffer.
#[derive(Debug, Default)]
pub struct FlatImageLayout {
    tensors: Vec<FlatTensorMeta>,
    cursor: u64,
}

impl FlatImageLayout {
    pub fn new() -> Self {
        Self::default()
    }

    /// Reserves a 256-byte aligned tensor slot and returns its byte offset in the data payload.
    pub fn reserve(
        &mut self,
        name: impl Into<String>,
        byte_len: usize,
        shape: Vec<usize>,
        dtype: FlatDType,
        tensor_scale: f32,
    ) -> u64 {
        let align = FLAT_TENSOR_ALIGN as u64;
        let offset = self.cursor.div_ceil(align) * align;
        self.tensors.push(FlatTensorMeta {
            name: name.into(),
            offset,
            len: byte_len as u64,
            shape,
            dtype,
            tensor_scale,
        });
        self.cursor = offset + byte_len as u64;
        offset
    }

    /// Total payload byte length padded up to a 4 KiB `O_DIRECT` block boundary.
    pub fn padded_data_len(&self) -> usize {
        let blk = DIRECT_IO_BLOCK_SIZE as u64;
        (self.cursor.max(blk).div_ceil(blk) * blk) as usize
    }

    pub fn tensors(&self) -> &[FlatTensorMeta] {
        &self.tensors
    }

    /// Builds a validated `FlatImageHeader` for an externally-owned buffer (such as GB10
    /// `cuMemAllocManaged` unified memory) that already contains the packed tensor payload.
    pub fn build_header_for_payload(
        self,
        precision: impl Into<String>,
        payload: &[u8],
    ) -> Result<FlatImageHeader, WeightsError> {
        let data_len = self.padded_data_len();
        if payload.len() < data_len {
            return Err(WeightsError::InvalidFlatImage(format!(
                "payload length {} is smaller than layout data_len {data_len}",
                payload.len()
            )));
        }
        let checksum = compute_payload_checksum(&payload[..data_len], &self.tensors);
        Ok(FlatImageHeader {
            version: 1,
            precision: precision.into(),
            data_offset: FLAT_DATA_ALIGN as u64,
            data_len: data_len as u64,
            checksum_fnv1a64: checksum,
            tensors: self.tensors,
        })
    }

    /// Finalizes a populated `MmapHugeAnon` buffer into a validated `FlatWeightImage`.
    pub fn finalize(
        self,
        precision: impl Into<String>,
        backing: MmapHugeAnon,
    ) -> Result<FlatWeightImage, WeightsError> {
        let data_len = self.padded_data_len();
        if backing.len() < data_len {
            return Err(WeightsError::InvalidFlatImage(format!(
                "backing length {} is smaller than layout data_len {data_len}",
                backing.len()
            )));
        }
        let checksum = compute_payload_checksum(&backing.as_slice()[..data_len], &self.tensors);
        let header = FlatImageHeader {
            version: 1,
            precision: precision.into(),
            data_offset: FLAT_DATA_ALIGN as u64,
            data_len: data_len as u64,
            checksum_fnv1a64: checksum,
            tensors: self.tensors,
        };
        FlatWeightImage::from_parts(header, FlatImageBacking::HugeAnon(backing), 0)
    }
}

#[derive(Debug)]
enum FlatImageBacking {
    HugeAnon(MmapHugeAnon),
    MmapFile(Mmap),
}

/// Ready-to-run, 2 MiB-aligned flat model weight image.
///
/// On NVIDIA GB10 (`PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES = 1`), `data_ptr() as u64`
/// (plus any tensor's `offset`) is directly usable as a GPU device pointer with zero copies and
/// zero `cuMemHostRegister` overhead.
#[derive(Debug)]
pub struct FlatWeightImage {
    header: FlatImageHeader,
    index: HashMap<String, usize>,
    backing: FlatImageBacking,
    data_offset_in_backing: usize,
}

impl FlatWeightImage {
    fn from_parts(
        header: FlatImageHeader,
        backing: FlatImageBacking,
        data_offset_in_backing: usize,
    ) -> Result<Self, WeightsError> {
        let mut index = HashMap::with_capacity(header.tensors.len());
        for (i, meta) in header.tensors.iter().enumerate() {
            let end = meta.offset.checked_add(meta.len).ok_or_else(|| {
                WeightsError::InvalidFlatImage(format!("tensor `{}` offset overflow", meta.name))
            })?;
            if end > header.data_len {
                return Err(WeightsError::TensorOutOfBounds {
                    name: meta.name.clone(),
                    end: end as usize,
                    file_len: header.data_len as usize,
                });
            }
            index.insert(meta.name.clone(), i);
        }
        Ok(Self {
            header,
            index,
            backing,
            data_offset_in_backing,
        })
    }

    pub fn header(&self) -> &FlatImageHeader {
        &self.header
    }

    pub fn data_len(&self) -> usize {
        self.header.data_len as usize
    }

    /// Returns the 2 MiB-aligned base pointer of the packed tensor payload.
    pub fn data_ptr(&self) -> *const u8 {
        let base = match &self.backing {
            FlatImageBacking::HugeAnon(b) => b.as_ptr(),
            FlatImageBacking::MmapFile(m) => m.as_ptr(),
        };
        // SAFETY: `data_offset_in_backing + data_len` is validated against backing size on load.
        unsafe { base.add(self.data_offset_in_backing) }
    }

    pub fn data_slice(&self) -> &[u8] {
        // SAFETY: `[data_ptr, data_ptr + data_len)` lies strictly inside the owned backing.
        unsafe { std::slice::from_raw_parts(self.data_ptr(), self.data_len()) }
    }

    pub fn tensor_meta(&self, name: &str) -> Option<&FlatTensorMeta> {
        self.index.get(name).map(|&i| &self.header.tensors[i])
    }

    /// Returns `(aligned_ptr, meta)` for zero-copy GPU dispatch on GB10 ATS unified memory.
    pub fn tensor_ptr(&self, name: &str) -> Result<(*const u8, &FlatTensorMeta), WeightsError> {
        let meta = self
            .tensor_meta(name)
            .ok_or_else(|| WeightsError::TensorNotFound(name.to_string()))?;
        // SAFETY: `meta.offset + meta.len <= data_len` was validated in `from_parts`.
        let ptr = unsafe { self.data_ptr().add(meta.offset as usize) };
        Ok((ptr, meta))
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8], WeightsError> {
        let (ptr, meta) = self.tensor_ptr(name)?;
        // SAFETY: `meta.offset + meta.len <= data_len` was validated in `from_parts`.
        Ok(unsafe { std::slice::from_raw_parts(ptr, meta.len as usize) })
    }

    /// Writes the entire flat image atomically to `path` (`<path>.tmp` -> `sync_data` -> `rename`).
    pub fn save_atomic(&self, path: &Path) -> Result<u64, WeightsError> {
        save_flat_payload_atomic(&self.header, self.data_slice(), path)
    }

    /// Loads the flat image at maximum cold-SSD bandwidth using `num_threads` parallel `pread`
    /// workers (`O_DIRECT` on Linux when supported) straight into ONE 2 MiB-aligned hugepage buffer.
    pub fn load_direct_parallel(
        path: &Path,
        num_threads: usize,
    ) -> Result<(Self, FlatLoadStats), WeightsError> {
        Self::load_direct_parallel_with_options(
            path,
            FlatLoadOptions {
                threads: num_threads,
                use_o_direct: true,
                verify_checksum: true,
            },
        )
    }

    /// Loads the flat image using caller-supplied [`FlatLoadOptions`] (e.g.
    /// [`FlatLoadOptions::fast_serverless()`] to skip the CPU checksum pass on immutable caches).
    pub fn load_direct_parallel_with_options(
        path: &Path,
        options: FlatLoadOptions,
    ) -> Result<(Self, FlatLoadStats), WeightsError> {
        let t0 = Instant::now();
        let (header, file_len) = read_and_validate_header(path)?;
        let data_offset = header.data_offset as usize;
        let data_len = header.data_len as usize;
        if data_offset + data_len > file_len {
            return Err(WeightsError::InvalidFlatImage(format!(
                "file length {file_len} < header data end {}",
                data_offset + data_len
            )));
        }

        let mut backing = MmapHugeAnon::new(data_len)?;
        let (file, used_o_direct) = if options.use_o_direct {
            open_direct_or_fallback(path)?
        } else {
            (File::open(path)?, false)
        };
        let threads = options.threads.clamp(1, 32);

        // Partition payload across threads on 2 MiB boundaries so every `O_DIRECT` pread is aligned.
        let raw_per_thread = data_len.div_ceil(threads);
        let stride = raw_per_thread
            .div_ceil(FLAT_DATA_ALIGN)
            .checked_mul(FLAT_DATA_ALIGN)
            .unwrap_or(data_len);

        let base_addr = backing.as_mut_ptr() as usize;
        let read_err = std::sync::Mutex::new(None::<std::io::Error>);
        std::thread::scope(|scope| {
            for t in 0..threads {
                let start = t * stride;
                if start >= data_len {
                    break;
                }
                let end = (start + stride).min(data_len);
                let f_ref = &file;
                let err_ref = &read_err;
                scope.spawn(move || {
                    // SAFETY: `[start, end)` intervals are strictly disjoint across threads and
                    // lie within `backing`'s `[0, data_len)` valid anonymous mmap allocation.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut((base_addr + start) as *mut u8, end - start)
                    };
                    let mut pos = 0usize;
                    while pos < dst.len() {
                        let step = (dst.len() - pos).min(DIRECT_CHUNK_BYTES);
                        if let Err(e) = f_ref.read_exact_at(
                            &mut dst[pos..pos + step],
                            (data_offset + start + pos) as u64,
                        ) {
                            let mut guard = err_ref.lock().unwrap();
                            if guard.is_none() {
                                *guard = Some(e);
                            }
                            return;
                        }
                        pos += step;
                    }
                });
            }
        });
        if let Some(e) = read_err.into_inner().unwrap() {
            return Err(WeightsError::Io(e));
        }

        if options.verify_checksum {
            let actual_checksum =
                compute_payload_checksum(&backing.as_slice()[..data_len], &header.tensors);
            if actual_checksum != header.checksum_fnv1a64 {
                return Err(WeightsError::InvalidFlatImage(format!(
                    "checksum mismatch: expected {:#018x}, got {:#018x}",
                    header.checksum_fnv1a64, actual_checksum
                )));
            }
        }

        let img = Self::from_parts(header, FlatImageBacking::HugeAnon(backing), 0)?;
        let elapsed_s = t0.elapsed().as_secs_f64();
        let stats = FlatLoadStats {
            mode: if used_o_direct {
                "direct-o_direct-parallel"
            } else {
                "direct-buffered-parallel"
            },
            bytes_loaded: data_len,
            elapsed_ms: elapsed_s * 1000.0,
            gb_per_sec: (data_len as f64 / 1e9) / elapsed_s.max(1e-9),
            used_o_direct,
            threads,
        };
        Ok((img, stats))
    }

    /// Zero-copy `mmap(MAP_SHARED)` loader for instant warm-RAM or `/dev/shm` boot on GB10 ATS.
    ///
    /// When `populate_threads > 0`, faults all 2 MiB page-table entries in parallel across
    /// `populate_threads` threads before returning so the first GPU pass has zero page-fault latency.
    pub fn load_mmap_zero_copy(
        path: &Path,
        populate_threads: usize,
    ) -> Result<(Self, FlatLoadStats), WeightsError> {
        let t0 = Instant::now();
        let (header, file_len) = read_and_validate_header(path)?;
        let data_offset = header.data_offset as usize;
        let data_len = header.data_len as usize;
        if data_offset + data_len > file_len {
            return Err(WeightsError::InvalidFlatImage(format!(
                "file length {file_len} < header data end {}",
                data_offset + data_len
            )));
        }

        let file = File::open(path)?;
        // SAFETY: Read-only shared mapping of immutable `.q4bin` file; lifetime owned by `FlatWeightImage`.
        let mmap = unsafe { Mmap::map(&file)? };

        #[cfg(target_os = "linux")]
        {
            let ptr = unsafe { mmap.as_ptr().add(data_offset) } as *mut libc::c_void;
            // SAFETY: Valid mapped range `[ptr, ptr + data_len)`.
            unsafe {
                let _ = libc::madvise(ptr, data_len, libc::MADV_HUGEPAGE);
                let _ = libc::madvise(ptr, data_len, libc::MADV_WILLNEED);
            }
        }

        if populate_threads > 0 {
            let threads = populate_threads.clamp(1, 32);
            let slice = &mmap[data_offset..data_offset + data_len];
            let chunk = slice.len().div_ceil(threads);
            let sink = std::sync::atomic::AtomicU64::new(0);
            std::thread::scope(|scope| {
                for t in 0..threads {
                    let start = t * chunk;
                    if start >= slice.len() {
                        break;
                    }
                    let end = (start + chunk).min(slice.len());
                    let part = &slice[start..end];
                    let sink_ref = &sink;
                    scope.spawn(move || {
                        let mut acc = 0u64;
                        let mut i = 0usize;
                        while i < part.len() {
                            acc = acc.wrapping_add(part[i] as u64);
                            i += 4096;
                        }
                        sink_ref.fetch_add(acc, std::sync::atomic::Ordering::Relaxed);
                    });
                }
            });
            std::hint::black_box(sink.load(std::sync::atomic::Ordering::Relaxed));
        }

        let payload = &mmap[data_offset..data_offset + data_len];
        let actual_checksum = compute_payload_checksum(payload, &header.tensors);
        if actual_checksum != header.checksum_fnv1a64 {
            return Err(WeightsError::InvalidFlatImage(format!(
                "checksum mismatch: expected {:#018x}, got {:#018x}",
                header.checksum_fnv1a64, actual_checksum
            )));
        }

        let img = Self::from_parts(header, FlatImageBacking::MmapFile(mmap), data_offset)?;
        let elapsed_s = t0.elapsed().as_secs_f64();
        let stats = FlatLoadStats {
            mode: if populate_threads > 0 {
                "mmap-zero-copy-populated"
            } else {
                "mmap-zero-copy-lazy"
            },
            bytes_loaded: data_len,
            elapsed_ms: elapsed_s * 1000.0,
            gb_per_sec: (data_len as f64 / 1e9) / elapsed_s.max(1e-9),
            used_o_direct: false,
            threads: populate_threads.max(1),
        };
        Ok((img, stats))
    }
}

/// Reads and validates only the `.q4bin` header so a caller can allocate an external buffer
/// (such as GB10 `cuMemAllocManaged`) of exact size `header.data_len`.
pub fn read_flat_image_header(path: &Path) -> Result<FlatImageHeader, WeightsError> {
    let (header, file_len) = read_and_validate_header(path)?;
    let end = (header.data_offset as usize).saturating_add(header.data_len as usize);
    if end > file_len {
        return Err(WeightsError::InvalidFlatImage(format!(
            "file length {file_len} < header data end {end}"
        )));
    }
    Ok(header)
}

/// Atomically writes a `.q4bin` file from an externally owned payload buffer (e.g. `ManagedBuffer`).
pub fn save_flat_payload_atomic(
    header: &FlatImageHeader,
    payload: &[u8],
    path: &Path,
) -> Result<u64, WeightsError> {
    let header_json = serde_json::to_vec(header)?;
    let header_region_len = 16 + header_json.len();
    if header_region_len > FLAT_DATA_ALIGN {
        return Err(WeightsError::InvalidFlatImage(format!(
            "serialized header ({header_region_len} bytes) exceeds 2 MiB FLAT_DATA_ALIGN"
        )));
    }

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }

    let mut tmp_name = path
        .file_name()
        .map(|n| n.to_os_string())
        .unwrap_or_else(|| std::ffi::OsString::from("weights.q4bin"));
    static FLAT_TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = FLAT_TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    tmp_name.push(format!(".{}.{seq}.tmp", std::process::id()));
    let tmp_path = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
        _ => std::path::PathBuf::from(tmp_name),
    };
    let mut f = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&tmp_path)?;

    f.write_all(&FLAT_IMAGE_MAGIC)?;
    f.write_all(&(header_json.len() as u64).to_le_bytes())?;
    f.write_all(&header_json)?;

    let pad_len = FLAT_DATA_ALIGN - header_region_len;
    let zeros = vec![0u8; pad_len.min(64 * 1024)];
    let mut rem = pad_len;
    while rem > 0 {
        let chunk = rem.min(zeros.len());
        f.write_all(&zeros[..chunk])?;
        rem -= chunk;
    }

    let total_file_len = FLAT_DATA_ALIGN as u64 + payload.len() as u64;
    f.set_len(total_file_len)?;
    let num_threads = 8usize.min(payload.len().div_ceil(DIRECT_CHUNK_BYTES)).max(1);
    let chunk_per_thread = (payload.len().div_ceil(num_threads))
        .div_ceil(FLAT_DATA_ALIGN)
        * FLAT_DATA_ALIGN;

    let write_err = std::sync::Mutex::new(None::<std::io::Error>);
    std::thread::scope(|scope| {
        for t in 0..num_threads {
            let start = t * chunk_per_thread;
            if start >= payload.len() {
                break;
            }
            let end = (start + chunk_per_thread).min(payload.len());
            let slice = &payload[start..end];
            let file_ref = &f;
            let err_ref = &write_err;
            scope.spawn(move || {
                let mut pos = 0usize;
                while pos < slice.len() {
                    let step = (slice.len() - pos).min(DIRECT_CHUNK_BYTES);
                    if let Err(e) = file_ref.write_all_at(
                        &slice[pos..pos + step],
                        FLAT_DATA_ALIGN as u64 + (start + pos) as u64,
                    ) {
                        let mut guard = err_ref.lock().unwrap();
                        if guard.is_none() {
                            *guard = Some(e);
                        }
                        return;
                    }
                    pos += step;
                }
            });
        }
    });
    if let Some(e) = write_err.into_inner().unwrap() {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(WeightsError::Io(e));
    }

    f.sync_data()?;
    drop(f);
    std::fs::rename(&tmp_path, path)?;
    Ok(total_file_len)
}

/// Streams a `.q4bin` payload into an externally allocated slice (such as GB10 `cuMemAllocManaged`
/// for full `227 GB/s` GPU-native bandwidth!) using `num_threads` parallel `O_DIRECT` (when
/// `use_o_direct = true`) or buffered `mmap`/page-cache parallel copy (when `use_o_direct = false`).
pub fn load_flat_payload_into_slice(
    path: &Path,
    header: &FlatImageHeader,
    dst: &mut [u8],
    num_threads: usize,
    use_o_direct: bool,
) -> Result<FlatLoadStats, WeightsError> {
    load_flat_payload_into_slice_with_options(
        path,
        header,
        dst,
        FlatLoadOptions {
            threads: num_threads,
            use_o_direct,
            verify_checksum: true,
        },
    )
}

/// Streams a `.q4bin` payload into an externally allocated slice using [`FlatLoadOptions`].
pub fn load_flat_payload_into_slice_with_options(
    path: &Path,
    header: &FlatImageHeader,
    dst: &mut [u8],
    options: FlatLoadOptions,
) -> Result<FlatLoadStats, WeightsError> {
    let t0 = Instant::now();
    let data_offset = header.data_offset as usize;
    let data_len = header.data_len as usize;
    if dst.len() < data_len {
        return Err(WeightsError::InvalidFlatImage(format!(
            "destination slice ({}) smaller than payload ({data_len})",
            dst.len()
        )));
    }
    let threads = options.threads.clamp(1, 32);

    let used_direct = if options.use_o_direct {
        let (file, got_direct) = open_direct_or_fallback(path)?;
        let raw_per_thread = data_len.div_ceil(threads);
        let stride = raw_per_thread
            .div_ceil(FLAT_DATA_ALIGN)
            .checked_mul(FLAT_DATA_ALIGN)
            .unwrap_or(data_len);
        let base_addr = dst.as_mut_ptr() as usize;
        let dst_aligned = base_addr.is_multiple_of(DIRECT_IO_BLOCK_SIZE);
        let read_err = std::sync::Mutex::new(None::<std::io::Error>);
        std::thread::scope(|scope| {
            for t in 0..threads {
                let start = t * stride;
                if start >= data_len {
                    break;
                }
                let end = (start + stride).min(data_len);
                let f_ref = &file;
                let err_ref = &read_err;
                scope.spawn(move || {
                    // SAFETY: `[start, end)` slices are disjoint across threads inside `dst`.
                    let out = unsafe {
                        std::slice::from_raw_parts_mut((base_addr + start) as *mut u8, end - start)
                    };
                    // Small per-thread 16 MiB aligned bounce buffer only if direct read into UVM fails.
                    let mut bounce: Option<MmapHugeAnon> = None;
                    let mut pos = 0usize;
                    while pos < out.len() {
                        let step = (out.len() - pos).min(DIRECT_CHUNK_BYTES);
                        let file_off = (data_offset + start + pos) as u64;
                        if dst_aligned && bounce.is_none() {
                            match f_ref.read_exact_at(&mut out[pos..pos + step], file_off) {
                                Ok(()) => {
                                    pos += step;
                                    continue;
                                }
                                Err(e) if got_direct => {
                                    // UVM VMA rejected direct DMA (EFAULT/EINVAL): fall back to
                                    // per-thread 16 MiB O_DIRECT bounce + 120 GB/s memcpy!
                                    let _ = e;
                                    match MmapHugeAnon::new(DIRECT_CHUNK_BYTES) {
                                        Ok(b) => bounce = Some(b),
                                        Err(_) => {
                                            let mut guard = err_ref.lock().unwrap();
                                            if guard.is_none() {
                                                *guard = Some(std::io::Error::other(
                                                    "failed to allocate O_DIRECT bounce buffer",
                                                ));
                                            }
                                            return;
                                        }
                                    }
                                }
                                Err(e) => {
                                    let mut guard = err_ref.lock().unwrap();
                                    if guard.is_none() {
                                        *guard = Some(e);
                                    }
                                    return;
                                }
                            }
                        }
                        if let Some(ref mut b) = bounce {
                            let buf_slice = &mut b.as_mut_slice()[..step];
                            if let Err(e) = f_ref.read_exact_at(buf_slice, file_off) {
                                let mut guard = err_ref.lock().unwrap();
                                if guard.is_none() {
                                    *guard = Some(e);
                                }
                                return;
                            }
                            out[pos..pos + step].copy_from_slice(buf_slice);
                        } else if let Err(e) = f_ref.read_exact_at(&mut out[pos..pos + step], file_off) {
                            let mut guard = err_ref.lock().unwrap();
                            if guard.is_none() {
                                *guard = Some(e);
                            }
                            return;
                        }
                        pos += step;
                    }
                });
            }
        });
        if let Some(e) = read_err.into_inner().unwrap() {
            return Err(WeightsError::Io(e));
        }
        got_direct
    } else {
        // Warm OS page-cache / tmpfs ultra-fast 20-core parallel memcpy into cuMemAllocManaged!
        let file = File::open(path)?;
        // SAFETY: Read-only mapping of immutable `.q4bin` file for the duration of the copy.
        let mmap = unsafe { Mmap::map(&file)? };
        let src_all = &mmap[data_offset..data_offset + data_len];
        let chunk = data_len.div_ceil(threads);
        let base_addr = dst.as_mut_ptr() as usize;
        std::thread::scope(|scope| {
            for t in 0..threads {
                let start = t * chunk;
                if start >= data_len {
                    break;
                }
                let end = (start + chunk).min(data_len);
                let src = &src_all[start..end];
                scope.spawn(move || {
                    // SAFETY: Disjoint `[start, end)` slices inside `dst`.
                    let out = unsafe {
                        std::slice::from_raw_parts_mut((base_addr + start) as *mut u8, end - start)
                    };
                    out.copy_from_slice(src);
                });
            }
        });
        false
    };

    if options.verify_checksum {
        let actual_checksum = compute_payload_checksum(&dst[..data_len], &header.tensors);
        if actual_checksum != header.checksum_fnv1a64 {
            return Err(WeightsError::InvalidFlatImage(format!(
                "checksum mismatch: expected {:#018x}, got {:#018x}",
                header.checksum_fnv1a64, actual_checksum
            )));
        }
    }

    let elapsed_s = t0.elapsed().as_secs_f64();
    Ok(FlatLoadStats {
        mode: if used_direct {
            "managed-o_direct-parallel"
        } else {
            "managed-warm-mmap-parallel"
        },
        bytes_loaded: data_len,
        elapsed_ms: elapsed_s * 1000.0,
        gb_per_sec: (data_len as f64 / 1e9) / elapsed_s.max(1e-9),
        used_o_direct: used_direct,
        threads,
    })
}

/// Streams a `.q4bin` payload in parallel `16 MiB` `O_DIRECT` (or warm `mmap`) chunks straight
/// into a caller-provided sink `on_chunk(offset, bytes)` (for example, overlapping 16-thread NVMe
/// reads with `cuMemcpyHtoD` straight into GPU-native `cuMemAlloc` with zero 21 GB staging RAM!).
pub fn stream_flat_payload_parallel<F>(
    path: &Path,
    header: &FlatImageHeader,
    num_threads: usize,
    use_o_direct: bool,
    on_chunk: F,
) -> Result<FlatLoadStats, WeightsError>
where
    F: Fn(usize, &[u8]) -> Result<(), WeightsError> + Sync,
{
    let t0 = Instant::now();
    let data_offset = header.data_offset as usize;
    let data_len = header.data_len as usize;
    let threads = num_threads.clamp(1, 32);

    let used_direct = if use_o_direct {
        let (file, got_direct) = open_direct_or_fallback(path)?;
        let raw_per_thread = data_len.div_ceil(threads);
        let stride = raw_per_thread
            .div_ceil(FLAT_DATA_ALIGN)
            .checked_mul(FLAT_DATA_ALIGN)
            .unwrap_or(data_len);
        let err_slot = std::sync::Mutex::new(None::<WeightsError>);
        std::thread::scope(|scope| {
            for t in 0..threads {
                let start = t * stride;
                if start >= data_len {
                    break;
                }
                let end = (start + stride).min(data_len);
                let f_ref = &file;
                let err_ref = &err_slot;
                let cb = &on_chunk;
                scope.spawn(move || {
                    let mut buf = match MmapHugeAnon::new(DIRECT_CHUNK_BYTES) {
                        Ok(b) => b,
                        Err(e) => {
                            let mut g = err_ref.lock().unwrap();
                            if g.is_none() {
                                *g = Some(e);
                            }
                            return;
                        }
                    };
                    let mut pos = start;
                    while pos < end {
                        let step = (end - pos).min(DIRECT_CHUNK_BYTES);
                        let slice = &mut buf.as_mut_slice()[..step];
                        if let Err(e) = f_ref.read_exact_at(slice, (data_offset + pos) as u64) {
                            let mut g = err_ref.lock().unwrap();
                            if g.is_none() {
                                *g = Some(WeightsError::Io(e));
                            }
                            return;
                        }
                        if let Err(e) = cb(pos, slice) {
                            let mut g = err_ref.lock().unwrap();
                            if g.is_none() {
                                *g = Some(e);
                            }
                            return;
                        }
                        pos += step;
                    }
                });
            }
        });
        if let Some(e) = err_slot.into_inner().unwrap() {
            return Err(e);
        }
        got_direct
    } else {
        let file = File::open(path)?;
        let chunk = data_len.div_ceil(threads);
        let err_slot = std::sync::Mutex::new(None::<WeightsError>);
        std::thread::scope(|scope| {
            for t in 0..threads {
                let start = t * chunk;
                if start >= data_len {
                    break;
                }
                let end = (start + chunk).min(data_len);
                let f_ref = &file;
                let err_ref = &err_slot;
                let cb = &on_chunk;
                scope.spawn(move || {
                    // Stage through a 16 MiB anonymous hugepage buffer so `cuMemcpyHtoD` never
                    // hits slow 4 KiB file-backed VMA page faults in the CUDA driver!
                    let mut buf = match MmapHugeAnon::new(DIRECT_CHUNK_BYTES) {
                        Ok(b) => b,
                        Err(e) => {
                            let mut g = err_ref.lock().unwrap();
                            if g.is_none() {
                                *g = Some(e);
                            }
                            return;
                        }
                    };
                    let mut pos = start;
                    while pos < end {
                        let step = (end - pos).min(DIRECT_CHUNK_BYTES);
                        let slice = &mut buf.as_mut_slice()[..step];
                        if let Err(e) = f_ref.read_exact_at(slice, (data_offset + pos) as u64) {
                            let mut g = err_ref.lock().unwrap();
                            if g.is_none() {
                                *g = Some(WeightsError::Io(e));
                            }
                            return;
                        }
                        if let Err(e) = cb(pos, slice) {
                            let mut g = err_ref.lock().unwrap();
                            if g.is_none() {
                                *g = Some(e);
                            }
                            return;
                        }
                        pos += step;
                    }
                });
            }
        });
        if let Some(e) = err_slot.into_inner().unwrap() {
            return Err(e);
        }
        false
    };

    let elapsed_s = t0.elapsed().as_secs_f64();
    Ok(FlatLoadStats {
        mode: if used_direct {
            "device-o_direct-overlapped"
        } else {
            "device-warm-mmap-overlapped"
        },
        bytes_loaded: data_len,
        elapsed_ms: elapsed_s * 1000.0,
        gb_per_sec: (data_len as f64 / 1e9) / elapsed_s.max(1e-9),
        used_o_direct: used_direct,
        threads,
    })
}

/// Swizzles row-major NVFP4 block-16 FP8 scale factors (`[rows, scale_cols]`) into NVIDIA
/// cuBLASLt / CUTLASS `sm_120a` `128 x 4` tile layout so FP4 Tensor Core GEMMs read scales
/// directly with zero runtime transpose.
///
/// Pads `rows` up to a multiple of `128` and `scale_cols` up to a multiple of `4` with zeros,
/// then packs each `128 x 4` tile (`512` bytes) as `32` warp-lane groups of
/// `(4 row-blocks of 32 rows x 4 scale columns)`.
pub fn swizzle_nvfp4_scales_128x4(
    scales: &[u8],
    rows: usize,
    scale_cols: usize,
) -> Result<Vec<u8>, WeightsError> {
    let expected = rows.checked_mul(scale_cols).ok_or_else(|| {
        WeightsError::ShapeMismatch("NVFP4 scale dimensions overflow usize".to_string())
    })?;
    if scales.len() != expected {
        return Err(WeightsError::ShapeMismatch(format!(
            "NVFP4 scale buffer length {} does not match {rows}x{scale_cols} ({expected})",
            scales.len()
        )));
    }
    if rows == 0 || scale_cols == 0 {
        return Ok(Vec::new());
    }

    let padded_rows = rows
        .div_ceil(128)
        .checked_mul(128)
        .ok_or_else(|| WeightsError::ShapeMismatch("padded NVFP4 scale rows overflow".into()))?;
    let padded_cols = scale_cols
        .div_ceil(4)
        .checked_mul(4)
        .ok_or_else(|| WeightsError::ShapeMismatch("padded NVFP4 scale cols overflow".into()))?;
    let total_out = padded_rows
        .checked_mul(padded_cols)
        .ok_or_else(|| WeightsError::ShapeMismatch("padded NVFP4 scale size overflow".into()))?;

    let col_tiles = padded_cols / 4;
    let mut out = vec![0u8; total_out];

    for r in 0..rows {
        let row_tile = r / 128;
        let lr = r % 128;
        let sub_block = lr / 32;
        let lane = lr % 32;
        let src_row_base = r * scale_cols;
        let tile_row_base = row_tile * col_tiles;
        let lane_sub_off = lane * 16 + sub_block * 4;

        for c in 0..scale_cols {
            let col_tile = c / 4;
            let lc = c % 4;
            let dst_idx = (tile_row_base + col_tile) * 512 + lane_sub_off + lc;
            out[dst_idx] = scales[src_row_base + c];
        }
    }

    Ok(out)
}

/// Exact inverse of [`swizzle_nvfp4_scales_128x4`]: unpacks cuBLASLt / CUTLASS `128 x 4`
/// swizzled block-16 FP8 scales back into row-major `[rows, scale_cols]`.
pub fn unswizzle_nvfp4_scales_128x4(
    swizzled: &[u8],
    rows: usize,
    scale_cols: usize,
) -> Result<Vec<u8>, WeightsError> {
    let expected_unswizzled = rows.checked_mul(scale_cols).ok_or_else(|| {
        WeightsError::ShapeMismatch("NVFP4 scale dimensions overflow usize".to_string())
    })?;
    if rows == 0 || scale_cols == 0 {
        if !swizzled.is_empty() {
            return Err(WeightsError::ShapeMismatch(format!(
                "expected empty swizzled buffer for {rows}x{scale_cols}, got {}",
                swizzled.len()
            )));
        }
        return Ok(Vec::new());
    }

    let padded_rows = rows
        .div_ceil(128)
        .checked_mul(128)
        .ok_or_else(|| WeightsError::ShapeMismatch("padded NVFP4 scale rows overflow".into()))?;
    let padded_cols = scale_cols
        .div_ceil(4)
        .checked_mul(4)
        .ok_or_else(|| WeightsError::ShapeMismatch("padded NVFP4 scale cols overflow".into()))?;
    let expected_swizzled = padded_rows
        .checked_mul(padded_cols)
        .ok_or_else(|| WeightsError::ShapeMismatch("padded NVFP4 scale size overflow".into()))?;
    if swizzled.len() != expected_swizzled {
        return Err(WeightsError::ShapeMismatch(format!(
            "swizzled NVFP4 scale length {} does not match padded {padded_rows}x{padded_cols} ({expected_swizzled})",
            swizzled.len()
        )));
    }

    let col_tiles = padded_cols / 4;
    let mut out = vec![0u8; expected_unswizzled];

    for r in 0..rows {
        let row_tile = r / 128;
        let lr = r % 128;
        let sub_block = lr / 32;
        let lane = lr % 32;
        let dst_row_base = r * scale_cols;
        let tile_row_base = row_tile * col_tiles;
        let lane_sub_off = lane * 16 + sub_block * 4;

        for c in 0..scale_cols {
            let col_tile = c / 4;
            let lc = c % 4;
            let src_idx = (tile_row_base + col_tile) * 512 + lane_sub_off + lc;
            out[dst_row_base + c] = swizzled[src_idx];
        }
    }

    Ok(out)
}

struct FreePoolState<B> {
    bufs: VecDeque<B>,
    next_chunk: usize,
    aborted: bool,
}

struct FreeStagingPool<B> {
    state: Mutex<FreePoolState<B>>,
    cv: Condvar,
}

impl<B> FreeStagingPool<B> {
    fn new(bufs: Vec<B>) -> Self {
        Self {
            state: Mutex::new(FreePoolState {
                bufs: VecDeque::from(bufs),
                next_chunk: 0,
                aborted: false,
            }),
            cv: Condvar::new(),
        }
    }

    fn claim_next(&self, num_chunks: usize) -> Option<(usize, B)> {
        let mut guard = self.state.lock().unwrap();
        loop {
            if guard.aborted || guard.next_chunk >= num_chunks {
                return None;
            }
            if let Some(buf) = guard.bufs.pop_front() {
                let idx = guard.next_chunk;
                guard.next_chunk += 1;
                if guard.next_chunk >= num_chunks {
                    self.cv.notify_all();
                }
                return Some((idx, buf));
            }
            guard = self.cv.wait(guard).unwrap();
        }
    }

    fn recycle(&self, buf: B) {
        let mut guard = self.state.lock().unwrap();
        if !guard.aborted {
            guard.bufs.push_back(buf);
            self.cv.notify_one();
        }
    }

    fn abort(&self) {
        let mut guard = self.state.lock().unwrap();
        guard.aborted = true;
        self.cv.notify_all();
    }
}

struct StreamingChecksumCollector {
    data_len: usize,
    ranges: Vec<(usize, usize)>,
    samples: Vec<Vec<u8>>,
}

impl StreamingChecksumCollector {
    fn new(data_len: usize) -> Self {
        let mut ranges = Vec::new();
        let mut samples = Vec::new();
        if data_len > 0 {
            for s in 0..CHECKSUM_SAMPLES {
                let start = if CHECKSUM_SAMPLES == 1 {
                    0
                } else {
                    (s * data_len.saturating_sub(CHECKSUM_SAMPLE_WIN)) / (CHECKSUM_SAMPLES - 1)
                };
                let end = (start + CHECKSUM_SAMPLE_WIN).min(data_len);
                ranges.push((start, end));
                samples.push(vec![0u8; end - start]);
            }
        }
        Self {
            data_len,
            ranges,
            samples,
        }
    }

    fn observe_chunk(&mut self, chunk_start: usize, chunk_bytes: &[u8]) {
        let chunk_end = chunk_start + chunk_bytes.len();
        for (&(win_start, win_end), win_buf) in self.ranges.iter().zip(self.samples.iter_mut()) {
            let lo = chunk_start.max(win_start);
            let hi = chunk_end.min(win_end);
            if lo < hi {
                win_buf[lo - win_start..hi - win_start]
                    .copy_from_slice(&chunk_bytes[lo - chunk_start..hi - chunk_start]);
            }
        }
    }

    fn finish(&self, tensors: &[FlatTensorMeta]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        fnv1a_mix(&mut h, &(self.data_len as u64).to_le_bytes());
        fnv1a_mix(&mut h, &(tensors.len() as u64).to_le_bytes());
        for t in tensors {
            fnv1a_mix(&mut h, t.name.as_bytes());
            fnv1a_mix(&mut h, &t.offset.to_le_bytes());
            fnv1a_mix(&mut h, &t.len.to_le_bytes());
        }
        for sample in &self.samples {
            fnv1a_mix(&mut h, sample);
        }
        h
    }
}

/// Streams a `.q4bin` payload sequentially in `16 MiB` chunks in strict ascending byte order using
/// caller-supplied reusable pinned staging buffers (`alloc_buf` / `on_chunk_async`).
///
/// Parallel NVMe reader workers fill staging buffers ahead while the caller dispatches ordered
/// async HtoD DMA (`on_chunk_async`) and receives monotonic VRAM readiness offsets via
/// `on_bytes_ready(bytes_ready)` so GPU compute can start on Vision + Layer 0 before Layer 39
/// finishes streaming.
pub fn stream_flat_payload_ordered_pipelined<B, A, C, P>(
    path: &Path,
    header: &FlatImageHeader,
    options: FlatLoadOptions,
    mut alloc_buf: A,
    mut on_chunk_async: C,
    mut on_bytes_ready: P,
) -> Result<FlatLoadStats, WeightsError>
where
    B: AsMut<[u8]> + Send,
    A: FnMut(usize) -> Result<B, WeightsError>,
    C: FnMut(usize, &[u8]) -> Result<(), WeightsError>,
    P: FnMut(usize),
{
    let t0 = Instant::now();
    let data_offset = header.data_offset as usize;
    let data_len = header.data_len as usize;
    let threads = options.threads.clamp(1, 32);

    if data_len == 0 {
        return Ok(FlatLoadStats {
            mode: "ordered-pipelined-buffered",
            bytes_loaded: 0,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            gb_per_sec: 0.0,
            used_o_direct: false,
            threads,
        });
    }

    let num_chunks = data_len.div_ceil(DIRECT_CHUNK_BYTES);
    let buf_bytes = data_len
        .min(DIRECT_CHUNK_BYTES)
        .div_ceil(DIRECT_IO_BLOCK_SIZE)
        * DIRECT_IO_BLOCK_SIZE;
    let ring_slots = num_chunks.min(threads.min(16)).max(1);

    let mut staging_bufs = Vec::with_capacity(ring_slots);
    let mut all_direct_aligned = true;
    for _ in 0..ring_slots {
        let mut buf = alloc_buf(buf_bytes)?;
        let slice = buf.as_mut();
        if slice.len() < buf_bytes {
            return Err(WeightsError::InvalidFlatImage(format!(
                "staging buffer length {} is smaller than required {buf_bytes}",
                slice.len()
            )));
        }
        if !(slice.as_ptr() as usize).is_multiple_of(DIRECT_IO_BLOCK_SIZE) {
            all_direct_aligned = false;
        }
        staging_bufs.push(buf);
    }

    let (file, used_direct) = if options.use_o_direct && all_direct_aligned {
        open_direct_or_fallback(path)?
    } else {
        (File::open(path)?, false)
    };

    let pool = FreeStagingPool::new(staging_bufs);
    let mut checksum = options
        .verify_checksum
        .then(|| StreamingChecksumCollector::new(data_len));
    let mut first_err: Option<WeightsError> = None;

    std::thread::scope(|scope| {
        let (ready_tx, ready_rx) =
            mpsc::channel::<Result<(usize, usize, usize, B), WeightsError>>();

        for _ in 0..ring_slots {
            let f_ref = &file;
            let pool_ref = &pool;
            let tx = ready_tx.clone();
            scope.spawn(move || {
                while let Some((chunk_idx, mut buf)) = pool_ref.claim_next(num_chunks) {
                    let offset = chunk_idx * DIRECT_CHUNK_BYTES;
                    let step = (data_len - offset).min(DIRECT_CHUNK_BYTES);
                    let read_len = if used_direct {
                        step.div_ceil(DIRECT_IO_BLOCK_SIZE) * DIRECT_IO_BLOCK_SIZE
                    } else {
                        step
                    };
                    let slice = &mut buf.as_mut()[..read_len];
                    if let Err(e) = f_ref.read_exact_at(slice, (data_offset + offset) as u64) {
                        pool_ref.abort();
                        let _ = tx.send(Err(WeightsError::Io(e)));
                        return;
                    }
                    if tx.send(Ok((chunk_idx, offset, step, buf))).is_err() {
                        return;
                    }
                }
            });
        }
        drop(ready_tx);

        let mut pending: BTreeMap<usize, (usize, usize, B)> = BTreeMap::new();
        let mut next_expected = 0usize;

        while next_expected < num_chunks {
            let msg = match ready_rx.recv() {
                Ok(m) => m,
                Err(_) => break,
            };
            match msg {
                Ok((chunk_idx, offset, step, buf)) => {
                    pending.insert(chunk_idx, (offset, step, buf));
                    while let Some((off, len, mut ready_buf)) = pending.remove(&next_expected) {
                        let bytes = &ready_buf.as_mut()[..len];
                        if let Some(ref mut collector) = checksum {
                            collector.observe_chunk(off, bytes);
                        }
                        if let Err(e) = on_chunk_async(off, bytes) {
                            pool.abort();
                            first_err = Some(e);
                            break;
                        }
                        on_bytes_ready(off + len);
                        pool.recycle(ready_buf);
                        next_expected += 1;
                    }
                    if first_err.is_some() {
                        break;
                    }
                }
                Err(e) => {
                    pool.abort();
                    first_err = Some(e);
                    break;
                }
            }
        }
        drop(ready_rx);
    });

    if let Some(e) = first_err {
        return Err(e);
    }

    if let Some(collector) = checksum {
        let actual = collector.finish(&header.tensors);
        if actual != header.checksum_fnv1a64 {
            return Err(WeightsError::InvalidFlatImage(format!(
                "checksum mismatch: expected {:#018x}, got {:#018x}",
                header.checksum_fnv1a64, actual
            )));
        }
    }

    let elapsed_s = t0.elapsed().as_secs_f64();
    Ok(FlatLoadStats {
        mode: if used_direct {
            "ordered-pipelined-o_direct"
        } else {
            "ordered-pipelined-buffered"
        },
        bytes_loaded: data_len,
        elapsed_ms: elapsed_s * 1000.0,
        gb_per_sec: (data_len as f64 / 1e9) / elapsed_s.max(1e-9),
        used_o_direct: used_direct,
        threads: ring_slots,
    })
}

/// Streams a `.q4bin` payload for network filesystems (MooseFS / Cloud Network Volumes) through a
/// bounded ring of reusable pinned slots while the caller thread issues async `HtoD` DMA.
///
/// [`NetworkRingPlan::readers`] persistent worker threads each take a free slot, claim the next
/// chunk from a shared counter and `pread` the whole chunk into that slot. Finished chunks reach
/// `on_chunk_async` in completion order with their payload offset, so one slow network round trip
/// holds only its own slot while the other readers and the GPU copy keep going. Claims still
/// advance in file order, so the kernel sees a forward-moving window, and on Linux each claim
/// issues `POSIX_FADV_WILLNEED` for the next 2 chunks past that window.
///
/// When `drop_page_cache_after_chunk` is enabled, issues `posix_fadvise(POSIX_FADV_DONTNEED)`
/// behind a `64 MiB` trailing window of contiguously consumed chunks (and evicts the tail on exit)
/// so dead `.q4bin` pages never steal 22 GB of DDR5 RAM from Engram.
pub fn stream_flat_payload_sequential_pipelined<B, A, C>(
    path: &Path,
    header: &FlatImageHeader,
    options: impl Into<FlatStreamOptions>,
    mut alloc_buf: A,
    mut on_chunk_async: C,
) -> Result<FlatLoadStats, WeightsError>
where
    B: AsMut<[u8]> + Send,
    A: FnMut(usize) -> Result<B, WeightsError>,
    C: FnMut(usize, &[u8]) -> Result<(), WeightsError>,
{
    let options: FlatStreamOptions = options.into();
    let t0 = Instant::now();
    let data_offset = header.data_offset as usize;
    let data_len = header.data_len as usize;

    if data_len == 0 {
        return Ok(FlatLoadStats {
            mode: "sequential-pipelined-network",
            bytes_loaded: 0,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            gb_per_sec: 0.0,
            used_o_direct: false,
            threads: 1,
        });
    }
    let plan = NetworkRingPlan::resolve(data_len, &options);
    let chunk_bytes = plan.chunk_bytes;
    let num_chunks = data_len.div_ceil(chunk_bytes);
    let buf_bytes = data_len
        .min(chunk_bytes)
        .div_ceil(DIRECT_IO_BLOCK_SIZE)
        * DIRECT_IO_BLOCK_SIZE;

    let mut staging_bufs = Vec::with_capacity(plan.ring_slots);
    for _ in 0..plan.ring_slots {
        let mut buf = alloc_buf(buf_bytes)?;
        let slice = buf.as_mut();
        if slice.len() < buf_bytes {
            return Err(WeightsError::InvalidFlatImage(format!(
                "staging buffer length {} is smaller than required {buf_bytes}",
                slice.len()
            )));
        }
        staging_bufs.push(buf);
    }

    // Read-ahead state is per descriptor, so every reader's descriptor gets the hint.
    let advise_sequential = |file: &File| {
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::io::AsRawFd;
            // SAFETY: Valid open read-only FD; advise sequential read-ahead across the payload.
            unsafe {
                let _ = libc::posix_fadvise(
                    file.as_raw_fd(),
                    data_offset as libc::off_t,
                    data_len as libc::off_t,
                    libc::POSIX_FADV_SEQUENTIAL,
                );
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = file;
    };
    let file = File::open(path)?;
    advise_sequential(&file);

    // One descriptor per reader: FUSE and some kernels serialize reads issued on a shared FD.
    // A reader whose open fails falls back to the shared descriptor.
    let worker_files: Vec<Option<File>> = (0..plan.readers.min(num_chunks))
        .map(|_| {
            let worker_file = File::open(path).ok();
            if let Some(f) = &worker_file {
                advise_sequential(f);
            }
            worker_file
        })
        .collect();

    let mut checksum = options
        .verify_checksum
        .then(|| StreamingChecksumCollector::new(data_len));
    let drop_cache = options.drop_page_cache_after_chunk
        && should_evict_q4bin_page_cache_for_host(
            (data_offset + data_len) as u64,
            mem_available_bytes(),
            options.unified_memory,
            std::env::var("QWEN4_Q4BIN_EVICT_PAGE_CACHE").ok().as_deref(),
        );
    let fadvise_willneed = plan.fadvise_willneed;

    let read_chunk = |worker: usize, dst: &mut [u8], off: usize| -> std::io::Result<()> {
        let file_ref = worker_files
            .get(worker)
            .and_then(Option::as_ref)
            .unwrap_or(&file);
        let file_off = data_offset + off;
        if fadvise_willneed {
            let ahead_start = off + dst.len();
            let ahead_end =
                (ahead_start + NETWORK_WILLNEED_LOOKAHEAD_CHUNKS * chunk_bytes).min(data_len);
            #[cfg(target_os = "linux")]
            if ahead_start < ahead_end {
                use std::os::unix::io::AsRawFd;
                // SAFETY: Valid open read-only FD; hint the next chunks past the claimed window.
                unsafe {
                    let _ = libc::posix_fadvise(
                        file_ref.as_raw_fd(),
                        (data_offset + ahead_start) as libc::off_t,
                        (ahead_end - ahead_start) as libc::off_t,
                        libc::POSIX_FADV_WILLNEED,
                    );
                }
            }
            #[cfg(not(target_os = "linux"))]
            let _ = (ahead_start, ahead_end);
        }
        file_ref.read_exact_at(dst, file_off as u64)
    };

    // Chunks complete out of order, so evict only behind the contiguous consumed prefix.
    let mut consumed = vec![false; num_chunks];
    let mut contiguous_chunks = 0usize;
    let mut dropped_up_to = 0usize;
    let consume = |off: usize, bytes: &[u8]| -> Result<(), WeightsError> {
        if let Some(ref mut collector) = checksum {
            collector.observe_chunk(off, bytes);
        }
        on_chunk_async(off, bytes)?;
        if drop_cache {
            consumed[off / chunk_bytes] = true;
            while contiguous_chunks < num_chunks && consumed[contiguous_chunks] {
                contiguous_chunks += 1;
            }
            let read_end = (contiguous_chunks * chunk_bytes).min(data_len);
            if read_end > SEQUENTIAL_DROP_TRAILING_BYTES {
                let drop_end = read_end - SEQUENTIAL_DROP_TRAILING_BYTES;
                if drop_end > dropped_up_to {
                    #[cfg(target_os = "linux")]
                    {
                        use std::os::unix::io::AsRawFd;
                        // SAFETY: Valid open read-only FD; evict already-consumed pages behind
                        // the 64 MiB trailing window.
                        unsafe {
                            let _ = libc::posix_fadvise(
                                file.as_raw_fd(),
                                (data_offset + dropped_up_to) as libc::off_t,
                                (drop_end - dropped_up_to) as libc::off_t,
                                libc::POSIX_FADV_DONTNEED,
                            );
                        }
                    }
                    dropped_up_to = drop_end;
                }
            }
        }
        Ok(())
    };

    let result = stream_ring_out_of_order(
        staging_bufs,
        data_len,
        chunk_bytes,
        plan.readers,
        read_chunk,
        consume,
    );

    if drop_cache {
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::io::AsRawFd;
            // SAFETY: Evict the remaining trailing 64 MiB window and header pages from OS page cache.
            unsafe {
                let _ = libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
            }
        }
    }
    drop(worker_files);
    drop(file);
    result?;

    if let Some(collector) = checksum {
        let actual = collector.finish(&header.tensors);
        if actual != header.checksum_fnv1a64 {
            return Err(WeightsError::InvalidFlatImage(format!(
                "checksum mismatch: expected {:#018x}, got {:#018x}",
                header.checksum_fnv1a64, actual
            )));
        }
    }

    let elapsed_s = t0.elapsed().as_secs_f64();
    Ok(FlatLoadStats {
        mode: "sequential-pipelined-network",
        bytes_loaded: data_len,
        elapsed_ms: elapsed_s * 1000.0,
        gb_per_sec: (data_len as f64 / 1e9) / elapsed_s.max(1e-9),
        used_o_direct: false,
        threads: plan.readers,
    })
}

/// Free-slot queue for [`stream_ring_out_of_order`]. Once `cancel` is set, waiting readers wake
/// and get `None`, and returned slots are dropped instead of being handed out again.
struct SlotRing<'a, B> {
    free: Mutex<VecDeque<B>>,
    cv: Condvar,
    cancel: &'a AtomicBool,
}

impl<B> SlotRing<'_, B> {
    fn acquire(&self) -> Option<B> {
        let mut free = self.free.lock().unwrap();
        loop {
            if self.cancel.load(Ordering::Acquire) {
                return None;
            }
            if let Some(buf) = free.pop_front() {
                return Some(buf);
            }
            free = self.cv.wait(free).unwrap();
        }
    }

    fn release(&self, buf: B) {
        let mut free = self.free.lock().unwrap();
        if !self.cancel.load(Ordering::Acquire) {
            free.push_back(buf);
            self.cv.notify_one();
        }
    }

    fn cancel(&self) {
        let _free = self.free.lock().unwrap();
        self.cancel.store(true, Ordering::Release);
        self.cv.notify_all();
    }
}

/// Reads `data_len` payload bytes in `chunk_bytes` chunks with `readers` persistent workers and
/// hands each finished chunk to `on_chunk(payload_offset, bytes)` in completion order. Each worker
/// calls `read_chunk(worker_index, dst, payload_offset)` with its own fixed index in `0..readers`.
///
/// Every chunk occupies one slot from `slots` from its read until `on_chunk` returns, so pinned
/// memory stays bounded by the slot count. The first reader or consumer error sets a shared cancel
/// flag: no new reads start, all workers are joined, and that error is returned.
fn stream_ring_out_of_order<B, R, C>(
    slots: Vec<B>,
    data_len: usize,
    chunk_bytes: usize,
    readers: usize,
    read_chunk: R,
    mut on_chunk: C,
) -> Result<(), WeightsError>
where
    B: AsMut<[u8]> + Send,
    R: Fn(usize, &mut [u8], usize) -> std::io::Result<()> + Sync,
    C: FnMut(usize, &[u8]) -> Result<(), WeightsError>,
{
    let num_chunks = data_len.div_ceil(chunk_bytes);
    let workers = readers.clamp(1, num_chunks.max(1));
    let cancel = AtomicBool::new(false);
    let ring = SlotRing {
        free: Mutex::new(VecDeque::from(slots)),
        cv: Condvar::new(),
        cancel: &cancel,
    };
    let next_chunk = AtomicUsize::new(0);

    std::thread::scope(|scope| {
        let (ready_tx, ready_rx) = mpsc::channel::<std::io::Result<(usize, usize, B)>>();
        for worker in 0..workers {
            let tx = ready_tx.clone();
            let (ring, next_chunk, read_chunk) = (&ring, &next_chunk, &read_chunk);
            scope.spawn(move || {
                while let Some(mut buf) = ring.acquire() {
                    let idx = next_chunk.fetch_add(1, Ordering::Relaxed);
                    if idx >= num_chunks {
                        ring.release(buf);
                        return;
                    }
                    let off = idx * chunk_bytes;
                    let len = (data_len - off).min(chunk_bytes);
                    match read_chunk(worker, &mut buf.as_mut()[..len], off) {
                        Ok(()) => {
                            if tx.send(Ok((off, len, buf))).is_err() {
                                return;
                            }
                        }
                        Err(e) => {
                            ring.cancel();
                            let _ = tx.send(Err(e));
                            return;
                        }
                    }
                }
            });
        }
        drop(ready_tx);

        let mut delivered = 0usize;
        while delivered < num_chunks {
            match ready_rx.recv() {
                Ok(Ok((off, len, mut buf))) => {
                    delivered += 1;
                    if let Err(e) = on_chunk(off, &buf.as_mut()[..len]) {
                        ring.cancel();
                        return Err(e);
                    }
                    ring.release(buf);
                }
                Ok(Err(e)) => {
                    ring.cancel();
                    return Err(WeightsError::Io(e));
                }
                Err(_) => {
                    return Err(WeightsError::InvalidFlatImage(format!(
                        "reader pool exited after {delivered} of {num_chunks} chunks"
                    )));
                }
            }
        }
        Ok(())
    })
}

/// Streams a `.q4bin` payload in `16 MiB` chunks through a FIFO ring of reusable pinned staging
/// buffers (`alloc_buf` / `on_chunk_async`) in completion order, eliminating Head-of-Line stalls
/// when callers upload independent disjoint VRAM ranges without needing monotonic byte ordering.
///
/// Accepts either [`FlatLoadOptions`] or [`FlatStreamOptions`]. When `sequential_read` is enabled,
/// automatically dispatches to [`stream_flat_payload_sequential_pipelined`] for MooseFS / network
/// volumes. When `drop_page_cache_after_chunk` is enabled on non-sequential runs, evicts the file
/// from the Linux OS page cache via [`drop_file_page_cache`] once streaming completes.
pub fn stream_flat_payload_pipelined<B, A, C>(
    path: &Path,
    header: &FlatImageHeader,
    options: impl Into<FlatStreamOptions>,
    mut alloc_buf: A,
    mut on_chunk_async: C,
) -> Result<FlatLoadStats, WeightsError>
where
    B: AsMut<[u8]> + Send,
    A: FnMut(usize) -> Result<B, WeightsError>,
    C: FnMut(usize, &[u8]) -> Result<(), WeightsError>,
{
    let options: FlatStreamOptions = options.into().resolve_for_path(path);
    if options.sequential_read {
        return stream_flat_payload_sequential_pipelined(
            path,
            header,
            options,
            alloc_buf,
            on_chunk_async,
        );
    }

    let t0 = Instant::now();
    let data_offset = header.data_offset as usize;
    let data_len = header.data_len as usize;
    let threads = options.threads.clamp(1, 32);
    let chunk_bytes = options
        .chunk_bytes
        .max(DIRECT_IO_BLOCK_SIZE)
        .div_ceil(DIRECT_IO_BLOCK_SIZE)
        * DIRECT_IO_BLOCK_SIZE;

    if data_len == 0 {
        return Ok(FlatLoadStats {
            mode: "pipelined-buffered",
            bytes_loaded: 0,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            gb_per_sec: 0.0,
            used_o_direct: false,
            threads,
        });
    }

    let num_chunks = data_len.div_ceil(chunk_bytes);
    let buf_bytes = data_len
        .min(chunk_bytes)
        .div_ceil(DIRECT_IO_BLOCK_SIZE)
        * DIRECT_IO_BLOCK_SIZE;
    let ring_slots = num_chunks.min(threads.min(16)).max(1);

    let mut staging_bufs = Vec::with_capacity(ring_slots);
    let mut all_direct_aligned = true;
    for _ in 0..ring_slots {
        let mut buf = alloc_buf(buf_bytes)?;
        let slice = buf.as_mut();
        if slice.len() < buf_bytes {
            return Err(WeightsError::InvalidFlatImage(format!(
                "staging buffer length {} is smaller than required {buf_bytes}",
                slice.len()
            )));
        }
        if !(slice.as_ptr() as usize).is_multiple_of(DIRECT_IO_BLOCK_SIZE) {
            all_direct_aligned = false;
        }
        staging_bufs.push(buf);
    }

    let (file, used_direct) = if options.use_o_direct && all_direct_aligned {
        open_direct_or_fallback(path)?
    } else {
        (File::open(path)?, false)
    };

    let pool = FreeStagingPool::new(staging_bufs);
    let mut checksum = options
        .verify_checksum
        .then(|| StreamingChecksumCollector::new(data_len));
    let mut first_err: Option<WeightsError> = None;

    std::thread::scope(|scope| {
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(usize, usize, B), WeightsError>>();

        for _ in 0..ring_slots {
            let f_ref = &file;
            let pool_ref = &pool;
            let tx = ready_tx.clone();
            scope.spawn(move || {
                while let Some((chunk_idx, mut buf)) = pool_ref.claim_next(num_chunks) {
                    let offset = chunk_idx * chunk_bytes;
                    let step = (data_len - offset).min(chunk_bytes);
                    let read_len = if used_direct {
                        step.div_ceil(DIRECT_IO_BLOCK_SIZE) * DIRECT_IO_BLOCK_SIZE
                    } else {
                        step
                    };
                    let slice = &mut buf.as_mut()[..read_len];
                    if let Err(e) = f_ref.read_exact_at(slice, (data_offset + offset) as u64) {
                        pool_ref.abort();
                        let _ = tx.send(Err(WeightsError::Io(e)));
                        return;
                    }
                    if tx.send(Ok((offset, step, buf))).is_err() {
                        return;
                    }
                }
            });
        }
        drop(ready_tx);

        for _ in 0..num_chunks {
            let msg = match ready_rx.recv() {
                Ok(m) => m,
                Err(_) => break,
            };
            match msg {
                Ok((off, len, mut ready_buf)) => {
                    let bytes = &ready_buf.as_mut()[..len];
                    if let Some(ref mut collector) = checksum {
                        collector.observe_chunk(off, bytes);
                    }
                    if let Err(e) = on_chunk_async(off, bytes) {
                        pool.abort();
                        first_err = Some(e);
                        break;
                    }
                    pool.recycle(ready_buf);
                }
                Err(e) => {
                    pool.abort();
                    first_err = Some(e);
                    break;
                }
            }
        }
        drop(ready_rx);
    });

    drop(file);
    if options.drop_page_cache_after_chunk {
        let _ = drop_file_page_cache(path);
    }

    if let Some(e) = first_err {
        return Err(e);
    }

    if let Some(collector) = checksum {
        let actual = collector.finish(&header.tensors);
        if actual != header.checksum_fnv1a64 {
            return Err(WeightsError::InvalidFlatImage(format!(
                "checksum mismatch: expected {:#018x}, got {:#018x}",
                header.checksum_fnv1a64, actual
            )));
        }
    }

    let elapsed_s = t0.elapsed().as_secs_f64();
    Ok(FlatLoadStats {
        mode: if used_direct {
            "pipelined-o_direct"
        } else {
            "pipelined-buffered"
        },
        bytes_loaded: data_len,
        elapsed_ms: elapsed_s * 1000.0,
        gb_per_sec: (data_len as f64 / 1e9) / elapsed_s.max(1e-9),
        used_o_direct: used_direct,
        threads: ring_slots,
    })
}

/// Evicts `path` from the Linux OS page cache (`posix_fadvise(POSIX_FADV_DONTNEED)`) so cold-SSD
/// benchmarks measure genuine NVMe transfers without root privileges.
pub fn drop_file_page_cache(path: &Path) -> Result<(), WeightsError> {
    let file = File::open(path)?;
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        // SAFETY: Valid open file descriptor; `0, 0` advises the entire file.
        let rc = unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
        if rc != 0 {
            return Err(WeightsError::SyscallFailed {
                op: "posix_fadvise(DONTNEED)",
                errno: rc,
            });
        }
    }
    drop(file);
    Ok(())
}

fn open_direct_or_fallback(path: &Path) -> Result<(File, bool), WeightsError> {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        if let Ok(f) = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)
        {
            return Ok((f, true));
        }
    }
    let f = File::open(path)?;
    Ok((f, false))
}

fn read_and_validate_header(path: &Path) -> Result<(FlatImageHeader, usize), WeightsError> {
    let mut f = File::open(path)?;
    let file_len = f.metadata()?.len() as usize;
    if file_len < 16 {
        return Err(WeightsError::InvalidFlatImage(format!(
            "file too small ({file_len} bytes) for Q4BIN header"
        )));
    }
    let mut prefix = [0u8; 16];
    f.read_exact(&mut prefix)?;
    if prefix[..8] != FLAT_IMAGE_MAGIC {
        return Err(WeightsError::InvalidFlatImage(
            "invalid Q4BIN magic bytes".to_string(),
        ));
    }
    let header_len = u64::from_le_bytes(prefix[8..16].try_into().expect("8 bytes")) as usize;
    if header_len == 0 || 16 + header_len > FLAT_DATA_ALIGN || 16 + header_len > file_len {
        return Err(WeightsError::InvalidFlatImage(format!(
            "invalid Q4BIN header length {header_len}"
        )));
    }
    let mut hdr_bytes = vec![0u8; header_len];
    f.seek(SeekFrom::Start(16))?;
    f.read_exact(&mut hdr_bytes)?;
    let header: FlatImageHeader = serde_json::from_slice(&hdr_bytes)?;
    if header.version != 1 {
        return Err(WeightsError::InvalidFlatImage(format!(
            "unsupported Q4BIN version {}",
            header.version
        )));
    }
    if header.data_offset as usize != FLAT_DATA_ALIGN {
        return Err(WeightsError::InvalidFlatImage(format!(
            "unexpected data_offset {}, expected {FLAT_DATA_ALIGN}",
            header.data_offset
        )));
    }
    Ok((header, file_len))
}

const CHECKSUM_SAMPLES: usize = 64;
const CHECKSUM_SAMPLE_WIN: usize = 512;

#[inline]
fn fnv1a_mix(hash: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *hash ^= b as u64;
        *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

/// Fast sampled FNV-1a 64-bit integrity checksum over tensor metadata + 64 evenly-spaced 512 B
/// payload blocks (detects truncation/corruption in < 0.1 ms even on a 24 GiB file).
fn compute_payload_checksum(payload: &[u8], tensors: &[FlatTensorMeta]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    fnv1a_mix(&mut h, &(payload.len() as u64).to_le_bytes());
    fnv1a_mix(&mut h, &(tensors.len() as u64).to_le_bytes());
    for t in tensors {
        fnv1a_mix(&mut h, t.name.as_bytes());
        fnv1a_mix(&mut h, &t.offset.to_le_bytes());
        fnv1a_mix(&mut h, &t.len.to_le_bytes());
    }
    if !payload.is_empty() {
        for s in 0..CHECKSUM_SAMPLES {
            let start = if CHECKSUM_SAMPLES == 1 {
                0
            } else {
                (s * payload.len().saturating_sub(CHECKSUM_SAMPLE_WIN)) / (CHECKSUM_SAMPLES - 1)
            };
            let end = (start + CHECKSUM_SAMPLE_WIN).min(payload.len());
            fnv1a_mix(&mut h, &payload[start..end]);
        }
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_flat_image_direct_parallel_and_mmap_zero_copy() {
        let dir = std::env::temp_dir().join(format!(
            "qwen4_flat_img_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test_model.q4bin");

        let mut layout = FlatImageLayout::new();
        let off_a = layout.reserve("layer0.w", 3 * 1024 * 1024 + 17, vec![1024, 1536], FlatDType::Bf16, 1.0);
        let off_b = layout.reserve("layer0.sc", 4096, vec![1024], FlatDType::F32, 0.25);
        assert_eq!(off_a % FLAT_TENSOR_ALIGN as u64, 0);
        assert_eq!(off_b % FLAT_TENSOR_ALIGN as u64, 0);

        let mut buf = MmapHugeAnon::new(layout.padded_data_len()).unwrap();
        assert_eq!((buf.as_ptr() as usize) % FLAT_DATA_ALIGN, 0);

        let data_a: Vec<u8> = (0..(3 * 1024 * 1024 + 17)).map(|i| ((i * 31) & 0xFF) as u8).collect();
        let data_b: Vec<u8> = (0..4096).map(|i| ((i * 7 + 3) & 0xFF) as u8).collect();
        buf.as_mut_slice()[off_a as usize..off_a as usize + data_a.len()].copy_from_slice(&data_a);
        buf.as_mut_slice()[off_b as usize..off_b as usize + data_b.len()].copy_from_slice(&data_b);

        let img = layout.finalize("fp8-dense", buf).unwrap();
        let written = img.save_atomic(&path).unwrap();
        assert_eq!(written as usize, FLAT_DATA_ALIGN + img.data_len());

        // Reload via multi-threaded O_DIRECT / pread path
        let (reloaded_direct, stats_d) = FlatWeightImage::load_direct_parallel(&path, 4).unwrap();
        assert_eq!((reloaded_direct.data_ptr() as usize) % FLAT_DATA_ALIGN, 0);
        assert_eq!(reloaded_direct.tensor_bytes("layer0.w").unwrap(), &data_a[..]);
        assert_eq!(reloaded_direct.tensor_bytes("layer0.sc").unwrap(), &data_b[..]);
        assert_eq!(reloaded_direct.tensor_meta("layer0.sc").unwrap().tensor_scale, 0.25);
        assert!(stats_d.bytes_loaded >= data_a.len() + data_b.len());

        // Reload via zero-copy mmap (lazy + populated)
        for pop in [0usize, 4usize] {
            let (reloaded_mm, _stats_m) = FlatWeightImage::load_mmap_zero_copy(&path, pop).unwrap();
            assert_eq!(reloaded_mm.tensor_bytes("layer0.w").unwrap(), &data_a[..]);
            assert_eq!(reloaded_mm.tensor_bytes("layer0.sc").unwrap(), &data_b[..]);
        }

        // Reload into externally owned slice (like GB10 cuMemAllocManaged) with both direct & warm paths
        let hdr = read_flat_image_header(&path).unwrap();
        let mut ext_buf = MmapHugeAnon::new(hdr.data_len as usize).unwrap();
        for use_direct in [true, false] {
            ext_buf.as_mut_slice().fill(0);
            let st = load_flat_payload_into_slice(&path, &hdr, ext_buf.as_mut_slice(), 4, use_direct)
                .unwrap();
            assert_eq!(st.bytes_loaded, hdr.data_len as usize);
            assert_eq!(
                &ext_buf.as_slice()[off_a as usize..off_a as usize + data_a.len()],
                &data_a[..]
            );
            assert_eq!(
                &ext_buf.as_slice()[off_b as usize..off_b as usize + data_b.len()],
                &data_b[..]
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn corrupted_flat_image_fails_checksum_validation() {
        let dir = std::env::temp_dir().join(format!(
            "qwen4_flat_img_corrupt_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("corrupt.q4bin");

        let mut layout = FlatImageLayout::new();
        let off = layout.reserve("w", 8192, vec![64, 64], FlatDType::Bf16, 1.0);
        let mut buf = MmapHugeAnon::new(layout.padded_data_len()).unwrap();
        buf.as_mut_slice()[off as usize..off as usize + 8192].fill(0x5A);
        let img = layout.finalize("stock", buf).unwrap();
        img.save_atomic(&path).unwrap();

        // Flip 1 byte in the payload on disk
        let mut f = OpenOptions::new().read(true).write(true).open(&path).unwrap();
        f.seek(SeekFrom::Start(FLAT_DATA_ALIGN as u64 + 10)).unwrap();
        f.write_all(&[0xA5]).unwrap();
        drop(f);

        assert!(matches!(
            FlatWeightImage::load_direct_parallel(&path, 2),
            Err(WeightsError::InvalidFlatImage(_))
        ));
        assert!(matches!(
            FlatWeightImage::load_mmap_zero_copy(&path, 0),
            Err(WeightsError::InvalidFlatImage(_))
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn invalid_magic_rejected_cleanly() {
        let path = std::env::temp_dir().join(format!("qwen4_bad_magic_{}.q4bin", std::process::id()));
        std::fs::write(&path, b"NOTMAGIC1234567890123456").unwrap();
        assert!(matches!(
            FlatWeightImage::load_direct_parallel(&path, 2),
            Err(WeightsError::InvalidFlatImage(_))
        ));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn flat_load_options_default_and_fast_serverless_skip_checksum() {
        let def = FlatLoadOptions::default();
        assert!(def.verify_checksum);
        assert!(def.threads >= 1);

        let fast = FlatLoadOptions::fast_serverless();
        assert!(!fast.verify_checksum);
        assert!(fast.use_o_direct);
        assert_eq!(fast.threads, 16);

        let dir = std::env::temp_dir().join(format!(
            "qwen4_flat_img_opts_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("opts.q4bin");

        let mut layout = FlatImageLayout::new();
        let off = layout.reserve("w", 8192, vec![64, 64], FlatDType::Bf16, 1.0);
        let mut buf = MmapHugeAnon::new(layout.padded_data_len()).unwrap();
        buf.as_mut_slice()[off as usize..off as usize + 8192].fill(0x5A);
        let img = layout.finalize("nvfp4", buf).unwrap();
        img.save_atomic(&path).unwrap();

        // Corrupt 1 byte so checksum mismatches.
        let mut f = OpenOptions::new().read(true).write(true).open(&path).unwrap();
        f.seek(SeekFrom::Start(FLAT_DATA_ALIGN as u64 + 10)).unwrap();
        f.write_all(&[0xA5]).unwrap();
        drop(f);

        // Default options verify checksum -> Err
        assert!(matches!(
            FlatWeightImage::load_direct_parallel_with_options(&path, def),
            Err(WeightsError::InvalidFlatImage(_))
        ));

        // fast_serverless skips checksum -> Ok with the modified byte intact
        let (reloaded, stats) =
            FlatWeightImage::load_direct_parallel_with_options(&path, fast).unwrap();
        assert_eq!(stats.bytes_loaded, 8192);
        assert_eq!(reloaded.tensor_bytes("w").unwrap()[10], 0xA5);

        // Slice loader also honors verify_checksum = false
        let hdr = read_flat_image_header(&path).unwrap();
        let mut dst = MmapHugeAnon::new(hdr.data_len as usize).unwrap();
        assert!(matches!(
            load_flat_payload_into_slice_with_options(&path, &hdr, dst.as_mut_slice(), def),
            Err(WeightsError::InvalidFlatImage(_))
        ));
        let st2 =
            load_flat_payload_into_slice_with_options(&path, &hdr, dst.as_mut_slice(), fast)
                .unwrap();
        assert_eq!(st2.bytes_loaded, 8192);
        assert_eq!(dst.as_slice()[10], 0xA5);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nvfp4_128x4_scale_swizzle_layout_and_roundtrip() {
        // 1. Exact single 128x4 tile: verify CUTLASS/cuBLASLt 32 groups x (4 row-blocks of 32 x 4 cols).
        let rows = 128usize;
        let scale_cols = 4usize;
        let mut scales = vec![0u8; rows * scale_cols];
        for r in 0..rows {
            for c in 0..scale_cols {
                scales[r * scale_cols + c] = ((r * 3 + c * 7 + 1) & 0xFF) as u8;
            }
        }
        let swizzled = swizzle_nvfp4_scales_128x4(&scales, rows, scale_cols).unwrap();
        assert_eq!(swizzled.len(), 512);

        // Lane 0 (bytes 0..16): rows {0, 32, 64, 96} x cols {0, 1, 2, 3}.
        for sub_block in 0..4 {
            let r = sub_block * 32;
            for c in 0..4 {
                assert_eq!(swizzled[sub_block * 4 + c], scales[r * scale_cols + c]);
            }
        }
        // Lane 31 (bytes 496..512): rows {31, 63, 95, 127} x cols {0, 1, 2, 3}.
        for sub_block in 0..4 {
            let r = sub_block * 32 + 31;
            for c in 0..4 {
                assert_eq!(
                    swizzled[31 * 16 + sub_block * 4 + c],
                    scales[r * scale_cols + c]
                );
            }
        }
        assert_eq!(
            unswizzle_nvfp4_scales_128x4(&swizzled, rows, scale_cols).unwrap(),
            scales
        );

        // 2. Non-multiple dimensions pad to 256 x 8 = 2048 bytes with zero padding and roundtrip cleanly.
        let r2 = 130usize;
        let c2 = 5usize;
        let scales2: Vec<u8> = (0..(r2 * c2)).map(|i| ((i * 19 + 5) % 251 + 1) as u8).collect();
        let sw2 = swizzle_nvfp4_scales_128x4(&scales2, r2, c2).unwrap();
        assert_eq!(sw2.len(), 256 * 8);
        // Padded row 130..256 or padded col 5..8 must be zero in swizzled output.
        let non_zero_count = sw2.iter().filter(|&&b| b != 0).count();
        assert_eq!(non_zero_count, r2 * c2);
        assert_eq!(unswizzle_nvfp4_scales_128x4(&sw2, r2, c2).unwrap(), scales2);

        // 3. Realistic Qwen4 projection scale matrix [2048, 128].
        let r3 = 2048usize;
        let c3 = 128usize;
        let scales3: Vec<u8> = (0..(r3 * c3)).map(|i| ((i * 13 + 7) & 0xFF) as u8).collect();
        let sw3 = swizzle_nvfp4_scales_128x4(&scales3, r3, c3).unwrap();
        assert_eq!(sw3.len(), r3 * c3);
        assert_eq!(unswizzle_nvfp4_scales_128x4(&sw3, r3, c3).unwrap(), scales3);

        // 4. Shape mismatch rejected cleanly.
        assert!(matches!(
            swizzle_nvfp4_scales_128x4(&[0u8; 10], 128, 4),
            Err(WeightsError::ShapeMismatch(_))
        ));
        assert!(matches!(
            unswizzle_nvfp4_scales_128x4(&[0u8; 10], 128, 4),
            Err(WeightsError::ShapeMismatch(_))
        ));
    }

    #[test]
    fn stream_flat_payload_ordered_pipelined_preserves_order_reuses_buffers_and_reports_progress() {
        let dir = std::env::temp_dir().join(format!(
            "qwen4_flat_img_pipelined_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("pipelined.q4bin");

        // 36 MiB payload -> 3 chunks (16 MiB, 16 MiB, 4 MiB) to exercise multi-chunk pipelining.
        let payload_len = 36 * 1024 * 1024;
        let mut layout = FlatImageLayout::new();
        let off = layout.reserve("vision_and_layers", payload_len, vec![payload_len], FlatDType::U8, 1.0);
        assert_eq!(off, 0);
        let mut buf = MmapHugeAnon::new(layout.padded_data_len()).unwrap();
        for (i, b) in buf.as_mut_slice()[..payload_len].iter_mut().enumerate() {
            *b = ((i.wrapping_mul(37) >> 8) ^ (i & 0xFF)) as u8;
        }
        let expected_hash = compute_payload_checksum(buf.as_slice(), layout.tensors());
        let expected_head = buf.as_slice()[..64].to_vec();
        let expected_mid = buf.as_slice()[16 * 1024 * 1024..16 * 1024 * 1024 + 64].to_vec();
        let expected_tail = buf.as_slice()[payload_len - 64..payload_len].to_vec();
        let img = layout.finalize("nvfp4-rtx5090", buf).unwrap();
        img.save_atomic(&path).unwrap();
        drop(img);

        let hdr = read_flat_image_header(&path).unwrap();
        assert_eq!(hdr.checksum_fnv1a64, expected_hash);

        let mut alloc_count = 0usize;
        let mut seen_offsets = Vec::new();
        let mut progress_offsets = Vec::new();
        let mut reassembled = vec![0u8; hdr.data_len as usize];

        let opts = FlatLoadOptions {
            threads: 2,
            use_o_direct: true,
            verify_checksum: true,
        };
        let stats = stream_flat_payload_ordered_pipelined(
            &path,
            &hdr,
            opts,
            |chunk_bytes| {
                alloc_count += 1;
                MmapHugeAnon::new(chunk_bytes)
            },
            |offset, bytes| {
                seen_offsets.push((offset, bytes.len()));
                reassembled[offset..offset + bytes.len()].copy_from_slice(bytes);
                Ok(())
            },
            |bytes_ready| {
                progress_offsets.push(bytes_ready);
            },
        )
        .unwrap();

        // Only 2 staging buffers allocated and reused across 3 chunks!
        assert_eq!(alloc_count, 2);
        assert_eq!(stats.bytes_loaded, payload_len);
        assert_eq!(
            seen_offsets,
            vec![
                (0, 16 * 1024 * 1024),
                (16 * 1024 * 1024, 16 * 1024 * 1024),
                (32 * 1024 * 1024, 4 * 1024 * 1024),
            ]
        );
        assert_eq!(
            progress_offsets,
            vec![16 * 1024 * 1024, 32 * 1024 * 1024, 36 * 1024 * 1024]
        );
        assert_eq!(&reassembled[..64], &expected_head[..]);
        assert_eq!(
            &reassembled[16 * 1024 * 1024..16 * 1024 * 1024 + 64],
            &expected_mid[..]
        );
        assert_eq!(&reassembled[payload_len - 64..payload_len], &expected_tail[..]);

        // Also test fast_serverless (verify_checksum: false) with non-page-aligned Vec<u8> staging buffers.
        let mut progress_fast = Vec::new();
        let stats_fast = stream_flat_payload_ordered_pipelined(
            &path,
            &hdr,
            FlatLoadOptions::fast_serverless(),
            |chunk_bytes| Ok(vec![0u8; chunk_bytes]),
            |_offset, _bytes| Ok(()),
            |bytes_ready| progress_fast.push(bytes_ready),
        )
        .unwrap();
        assert_eq!(stats_fast.bytes_loaded, payload_len);
        assert_eq!(
            progress_fast,
            vec![16 * 1024 * 1024, 32 * 1024 * 1024, 36 * 1024 * 1024]
        );

        // Callback error mid-stream must abort cleanly without hanging and propagate the error.
        let err = stream_flat_payload_ordered_pipelined(
            &path,
            &hdr,
            FlatLoadOptions {
                threads: 2,
                use_o_direct: false,
                verify_checksum: false,
            },
            |chunk_bytes| Ok(vec![0u8; chunk_bytes]),
            |offset, _bytes| {
                if offset > 0 {
                    return Err(WeightsError::InvalidFlatImage("synthetic abort".into()));
                }
                Ok(())
            },
            |_bytes_ready| {},
        );
        assert!(matches!(err, Err(WeightsError::InvalidFlatImage(_))));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn free_staging_pool_recycles_in_strict_fifo_order_so_async_dma_does_not_stall() {
        // With 3 slots [0, 1, 2], claiming all 3 and recycling 0 then 1 then 2 must return 0 first
        // (oldest completed DMA), NOT 2 (the just-launched DMA that a LIFO stack would return!).
        let pool = FreeStagingPool::new(vec![0usize, 1, 2]);
        let (c0, b0) = pool.claim_next(6).unwrap();
        let (c1, b1) = pool.claim_next(6).unwrap();
        let (c2, b2) = pool.claim_next(6).unwrap();
        assert_eq!((c0, c1, c2), (0, 1, 2));
        assert_eq!((b0, b1, b2), (0, 1, 2));

        pool.recycle(b0);
        pool.recycle(b1);
        pool.recycle(b2);

        let (c3, next0) = pool.claim_next(6).unwrap();
        let (c4, next1) = pool.claim_next(6).unwrap();
        let (c5, next2) = pool.claim_next(6).unwrap();
        assert_eq!((c3, c4, c5), (3, 4, 5));
        assert_eq!(
            (next0, next1, next2),
            (0, 1, 2),
            "FreeStagingPool must recycle in FIFO order, never LIFO"
        );
    }

    #[test]
    fn stream_flat_payload_pipelined_delivers_all_chunks_and_verifies_checksum() {
        let dir = std::env::temp_dir().join(format!(
            "qwen4_flat_img_unordered_pipe_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("unordered.q4bin");

        let payload_len = 36 * 1024 * 1024;
        let mut layout = FlatImageLayout::new();
        layout.reserve("w", payload_len, vec![payload_len], FlatDType::U8, 1.0);
        let mut buf = MmapHugeAnon::new(layout.padded_data_len()).unwrap();
        for (i, b) in buf.as_mut_slice()[..payload_len].iter_mut().enumerate() {
            *b = ((i.wrapping_mul(17) >> 7) ^ (i & 0xFF)) as u8;
        }
        let expected_head = buf.as_slice()[..64].to_vec();
        let expected_mid = buf.as_slice()[16 * 1024 * 1024..16 * 1024 * 1024 + 64].to_vec();
        let expected_tail = buf.as_slice()[payload_len - 64..payload_len].to_vec();
        let img = layout.finalize("nvfp4-rtx5090", buf).unwrap();
        img.save_atomic(&path).unwrap();
        drop(img);

        let hdr = read_flat_image_header(&path).unwrap();
        let mut reassembled = vec![0u8; hdr.data_len as usize];
        let mut covered = 0usize;
        let opts = FlatLoadOptions {
            threads: 3,
            use_o_direct: true,
            verify_checksum: true,
        };
        let stats = stream_flat_payload_pipelined(
            &path,
            &hdr,
            opts,
            MmapHugeAnon::new,
            |offset, bytes| {
                reassembled[offset..offset + bytes.len()].copy_from_slice(bytes);
                covered += bytes.len();
                Ok(())
            },
        )
        .unwrap();

        assert_eq!(stats.bytes_loaded, payload_len);
        assert_eq!(covered, payload_len);
        assert_eq!(&reassembled[..64], &expected_head[..]);
        assert_eq!(
            &reassembled[16 * 1024 * 1024..16 * 1024 * 1024 + 64],
            &expected_mid[..]
        );
        assert_eq!(&reassembled[payload_len - 64..payload_len], &expected_tail[..]);

        // Corrupt 1 byte -> verify_checksum = true must reject.
        let mut f = OpenOptions::new().read(true).write(true).open(&path).unwrap();
        f.seek(SeekFrom::Start(FLAT_DATA_ALIGN as u64 + 10)).unwrap();
        f.write_all(&[reassembled[10] ^ 0xFF]).unwrap();
        drop(f);

        let bad = stream_flat_payload_pipelined(
            &path,
            &hdr,
            opts,
            MmapHugeAnon::new,
            |_off, _bytes| Ok(()),
        );
        assert!(matches!(bad, Err(WeightsError::InvalidFlatImage(_))));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn network_volume_preset_and_sequential_pipelined_stream_preserve_order_and_ring_budget() {
        let net = FlatLoadOptions::network_volume();
        assert!(!net.verify_checksum);
        assert!(!net.use_o_direct);
        assert!(net.sequential_read);
        assert!(net.drop_page_cache_after_chunk);
        assert_eq!(net.chunk_bytes, 8 * 1024 * 1024);
        assert_eq!(net.parallel_readers, NETWORK_PARALLEL_READERS);
        assert_eq!(net.threads, 2);
        assert_eq!(net, FlatStreamOptions::network_volume());
        assert_eq!(FlatLoadMode::parse_mode("network"), Some(FlatLoadMode::Network));
        assert_eq!(FlatLoadMode::parse_mode("direct"), Some(FlatLoadMode::Direct));
        assert_eq!(FlatLoadMode::parse_mode("warm"), Some(FlatLoadMode::Warm));
        assert_eq!(FlatLoadMode::parse_mode("unknown"), None);

        let dir = std::env::temp_dir().join(format!(
            "qwen4_flat_img_seq_net_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("network.q4bin");

        // 72 MiB payload (> 64 MiB trailing drop window -> exercises trailing DONTNEED path too).
        let payload_len = 72 * 1024 * 1024;
        let mut layout = FlatImageLayout::new();
        layout.reserve("weights", payload_len, vec![payload_len], FlatDType::U8, 1.0);
        let mut buf = MmapHugeAnon::new(layout.padded_data_len()).unwrap();
        for (i, b) in buf.as_mut_slice()[..payload_len].iter_mut().enumerate() {
            *b = ((i.wrapping_mul(29) >> 6) ^ (i & 0xFF)) as u8;
        }
        let expected_head = buf.as_slice()[..64].to_vec();
        let expected_mid = buf.as_slice()[48 * 1024 * 1024..48 * 1024 * 1024 + 64].to_vec();
        let expected_tail = buf.as_slice()[payload_len - 64..payload_len].to_vec();
        let img = layout.finalize("nvfp4-rtx5090", buf).unwrap();
        img.save_atomic(&path).unwrap();
        drop(img);

        let hdr = read_flat_image_header(&path).unwrap();
        let mut alloc_count = 0usize;
        let mut seen = Vec::new();
        let mut reassembled = vec![0u8; hdr.data_len as usize];

        let mut verified_net = net;
        verified_net.verify_checksum = true;
        let stats = stream_flat_payload_sequential_pipelined(
            &path,
            &hdr,
            verified_net,
            |chunk_bytes| {
                alloc_count += 1;
                MmapHugeAnon::new(chunk_bytes)
            },
            |offset, bytes| {
                seen.push((offset, bytes.len()));
                reassembled[offset..offset + bytes.len()].copy_from_slice(bytes);
                Ok(())
            },
        )
        .unwrap();

        // 9 chunks of 8 MiB streamed through a 9-slot ring (12 default slots capped at the chunk
        // count); readers complete out of order, so compare the sorted chunk list.
        assert_eq!(alloc_count, 9);
        seen.sort_unstable();
        assert_eq!(stats.bytes_loaded, payload_len);
        assert!(!stats.used_o_direct);
        assert_eq!(stats.mode, "sequential-pipelined-network");
        assert_eq!(
            seen,
            (0..9)
                .map(|i| (i * 8 * 1024 * 1024, 8 * 1024 * 1024))
                .collect::<Vec<_>>()
        );
        assert_eq!(&reassembled[..64], &expected_head[..]);
        assert_eq!(
            &reassembled[48 * 1024 * 1024..48 * 1024 * 1024 + 64],
            &expected_mid[..]
        );
        assert_eq!(&reassembled[payload_len - 64..payload_len], &expected_tail[..]);

        // stream_flat_payload_pipelined with network_volume() dispatches to sequential reader too.
        let mut seen_dispatch = Vec::new();
        let stats_dispatch = stream_flat_payload_pipelined(
            &path,
            &hdr,
            FlatLoadOptions::network_volume(),
            |chunk_bytes| Ok(vec![0u8; chunk_bytes]),
            |offset, bytes| {
                seen_dispatch.push((offset, bytes.len()));
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(stats_dispatch.mode, "sequential-pipelined-network");
        seen_dispatch.sort_unstable();
        assert_eq!(seen_dispatch, seen);

        // Corrupt byte rejected when verify_checksum = true.
        let mut f = OpenOptions::new().read(true).write(true).open(&path).unwrap();
        f.seek(SeekFrom::Start(FLAT_DATA_ALIGN as u64 + 10)).unwrap();
        f.write_all(&[reassembled[10] ^ 0xFF]).unwrap();
        drop(f);

        let err = stream_flat_payload_sequential_pipelined(
            &path,
            &hdr,
            verified_net,
            |chunk_bytes| Ok(vec![0u8; chunk_bytes]),
            |_off, _bytes| Ok(()),
        );
        assert!(matches!(err, Err(WeightsError::InvalidFlatImage(_))));

        // Callback error mid-stream aborts cleanly without hanging.
        let abort_err = stream_flat_payload_sequential_pipelined(
            &path,
            &hdr,
            net,
            |chunk_bytes| Ok(vec![0u8; chunk_bytes]),
            |offset, _bytes| {
                if offset > 0 {
                    return Err(WeightsError::InvalidFlatImage("mid-stream abort".into()));
                }
                Ok(())
            },
        );
        assert!(matches!(abort_err, Err(WeightsError::InvalidFlatImage(_))));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn flat_load_mode_auto_parse_resolve_and_linux_fs_magic_classification() {
        // 1. Parse & stringify roundtrip for Auto alongside existing modes.
        assert_eq!(FlatLoadMode::parse_mode("auto"), Some(FlatLoadMode::Auto));
        assert_eq!(FlatLoadMode::parse_mode("AUTO"), Some(FlatLoadMode::Auto));
        assert_eq!(FlatLoadMode::Auto.as_str(), "auto");
        assert_eq!(FlatLoadMode::parse_mode("direct"), Some(FlatLoadMode::Direct));
        assert_eq!(FlatLoadMode::parse_mode("warm"), Some(FlatLoadMode::Warm));
        assert_eq!(FlatLoadMode::parse_mode("network"), Some(FlatLoadMode::Network));

        // 2. Pure Linux statfs f_type classification for local NVMe vs tmpfs vs network/FUSE vs unknown.
        for local_magic in [
            0xef53_i64,      // EXT4_SUPER_MAGIC
            0x5846_5342_i64, // XFS_SUPER_MAGIC
            0x794c_7630_i64, // OVERLAYFS_SUPER_MAGIC
            0x9123_683e_i64, // BTRFS_SUPER_MAGIC
        ] {
            assert_eq!(
                classify_linux_fs_magic(local_magic),
                FlatLoadMode::Direct,
                "local fs magic {local_magic:#x} must select Direct"
            );
        }
        assert_eq!(
            classify_linux_fs_magic(0x0102_1994_i64), // TMPFS_MAGIC
            FlatLoadMode::Warm,
            "tmpfs does not support O_DIRECT and must route to Warm"
        );
        for net_magic in [
            0x6573_5546_i64, // FUSE_SUPER_MAGIC (MooseFS)
            0x6969_i64,      // NFS_SUPER_MAGIC
            0xfe53_4d42_i64, // SMB2_SUPER_MAGIC
            0x00c3_6400_i64, // CEPH_SUPER_MAGIC
            0x0bd0_0bd0_i64, // LUSTRE_SUPER_MAGIC
            0x0102_1997_i64, // 9P_MAGIC
        ] {
            assert_eq!(
                classify_linux_fs_magic(net_magic),
                FlatLoadMode::Network,
                "network fs magic {net_magic:#x} must select Network"
            );
        }
        assert_eq!(classify_linux_fs_magic(0x1234_5678), FlatLoadMode::Warm);

        // 3. detect_flat_load_mode & FlatLoadMode::resolve behavior.
        let tmp_dir = std::env::temp_dir();
        let detected = detect_flat_load_mode(&tmp_dir);
        assert_ne!(detected, FlatLoadMode::Auto);
        #[cfg(not(target_os = "linux"))]
        assert_eq!(detected, FlatLoadMode::Warm);

        assert_eq!(FlatLoadMode::Auto.resolve(&tmp_dir), detected);
        assert_eq!(FlatLoadMode::Direct.resolve(&tmp_dir), FlatLoadMode::Direct);
        assert_eq!(FlatLoadMode::Warm.resolve(&tmp_dir), FlatLoadMode::Warm);
        assert_eq!(FlatLoadMode::Network.resolve(&tmp_dir), FlatLoadMode::Network);

        // 4. FlatStreamOptions Auto resolves dynamically against path and streams cleanly.
        let auto_opts = FlatStreamOptions::for_mode(FlatLoadMode::Auto, true);
        assert!(auto_opts.auto_detect);
        let resolved_opts = auto_opts.resolve_for_path(&tmp_dir);
        assert!(!resolved_opts.auto_detect);
        assert_eq!(resolved_opts, FlatStreamOptions::for_mode(detected, true));
        assert_eq!(
            FlatStreamOptions::for_mode_and_path(FlatLoadMode::Auto, &tmp_dir, false),
            FlatStreamOptions::for_mode(detected, false)
        );

        let dir = std::env::temp_dir().join(format!(
            "qwen4_flat_img_auto_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("auto.q4bin");

        let payload_len = 8 * 1024 * 1024;
        let mut layout = FlatImageLayout::new();
        layout.reserve("w", payload_len, vec![payload_len], FlatDType::U8, 1.0);
        let mut buf = MmapHugeAnon::new(layout.padded_data_len()).unwrap();
        for (i, b) in buf.as_mut_slice()[..payload_len].iter_mut().enumerate() {
            *b = ((i * 13 + 7) & 0xFF) as u8;
        }
        let img = layout.finalize("nvfp4-auto", buf).unwrap();
        img.save_atomic(&path).unwrap();
        drop(img);

        let hdr = read_flat_image_header(&path).unwrap();
        let mut got_bytes = 0usize;
        let stats = stream_flat_payload_pipelined(
            &path,
            &hdr,
            FlatStreamOptions::for_mode(FlatLoadMode::Auto, true),
            MmapHugeAnon::new,
            |_off, slice| {
                got_bytes += slice.len();
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(got_bytes, payload_len);
        assert_eq!(stats.bytes_loaded, payload_len);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn network_parallel_readers_match_single_reader_bytes_within_12_slot_ring() {
        // Presets: 16 parallel `pread` readers on network filesystems and on local NVMe, while the
        // network preset keeps `threads < 4` so the live engine's 4-slot pinned ring still fits.
        let net = FlatStreamOptions::network_volume();
        assert_eq!(net.parallel_readers, 16);
        assert!(net.threads < 4);
        assert_eq!(FlatStreamOptions::fast_serverless().parallel_readers, 16);
        assert_eq!(
            FlatStreamOptions::for_mode(FlatLoadMode::Direct, false).parallel_readers,
            16
        );
        assert_eq!(
            FlatStreamOptions::for_mode(FlatLoadMode::Network, true).parallel_readers,
            16
        );

        // LOAD_MODE=direct always wins over statfs auto-detection.
        let tmp_dir = std::env::temp_dir();
        let direct = FlatStreamOptions::for_mode(FlatLoadMode::Direct, false);
        assert_eq!(direct.resolve_for_path(&tmp_dir), direct);
        assert_eq!(
            FlatStreamOptions::for_mode_and_path(FlatLoadMode::Direct, &tmp_dir, false),
            direct
        );
        assert!(direct.use_o_direct && !direct.sequential_read && !direct.auto_detect);

        let dir = std::env::temp_dir().join(format!(
            "qwen4_flat_img_par_net_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("parallel.q4bin");

        // 72 MiB + odd tail: 10 chunks of 8 MiB fill the 12-slot ring budget (capped at 10) and
        // the last chunk is short.
        let payload_len = 72 * 1024 * 1024 + 12_345;
        let mut layout = FlatImageLayout::new();
        layout.reserve("weights", payload_len, vec![payload_len], FlatDType::U8, 1.0);
        let mut buf = MmapHugeAnon::new(layout.padded_data_len()).unwrap();
        for (i, b) in buf.as_mut_slice()[..payload_len].iter_mut().enumerate() {
            *b = ((i.wrapping_mul(31) >> 5) ^ (i >> 13)) as u8;
        }
        let img = layout.finalize("nvfp4-par", buf).unwrap();
        img.save_atomic(&path).unwrap();
        drop(img);
        let hdr = read_flat_image_header(&path).unwrap();

        let run = |readers: usize| {
            let mut opts = FlatStreamOptions::network_volume();
            opts.verify_checksum = true;
            opts.parallel_readers = readers;
            let mut allocs = 0usize;
            let mut out = vec![0u8; hdr.data_len as usize];
            let stats = stream_flat_payload_sequential_pipelined(
                &path,
                &hdr,
                opts,
                |chunk_bytes| {
                    allocs += 1;
                    Ok(vec![0u8; chunk_bytes])
                },
                |off, bytes| {
                    out[off..off + bytes.len()].copy_from_slice(bytes);
                    Ok(())
                },
            )
            .unwrap();
            (stats, allocs, out)
        };

        let (single_stats, single_allocs, single_bytes) = run(1);
        let (par_stats, par_allocs, par_bytes) = run(8);
        assert_eq!(single_stats.threads, 1);
        assert_eq!(par_stats.threads, 8);
        assert_eq!(par_stats.mode, "sequential-pipelined-network");
        assert_eq!(par_stats.bytes_loaded, hdr.data_len as usize);
        assert!(single_allocs <= NETWORK_RING_SLOTS && par_allocs <= NETWORK_RING_SLOTS);
        assert!(par_bytes == single_bytes, "parallel reader bytes diverged");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn statfs_probe_reports_fs_magic_number_name_and_resolved_mode() {
        assert_eq!(linux_fs_magic_name(0x6573_5546), "fuse");
        assert_eq!(linux_fs_magic_name(0xef53), "ext4");
        assert_eq!(linux_fs_magic_name(0x794c_7630), "overlayfs");
        assert_eq!(linux_fs_magic_name(0x6969), "nfs");
        assert_eq!(linux_fs_magic_name(0x1234_5678), "unknown");

        let fuse = FlatFsProbe {
            f_type: Some(0x6573_5546),
            fs_name: "fuse",
            mode: FlatLoadMode::Network,
        };
        assert_eq!(fuse.describe(), "statfs f_type=0x65735546 (fuse) -> network");
        let missing = FlatFsProbe {
            f_type: None,
            fs_name: "unavailable",
            mode: FlatLoadMode::Warm,
        };
        assert_eq!(missing.describe(), "statfs f_type=unavailable -> warm");

        let tmp_dir = std::env::temp_dir();
        let probe = probe_flat_filesystem(&tmp_dir);
        assert_eq!(probe.mode, detect_flat_load_mode(&tmp_dir));
        #[cfg(target_os = "linux")]
        {
            let magic = probe.f_type.expect("statfs must succeed on temp dir");
            assert_eq!(probe.mode, classify_linux_fs_magic(magic));
            assert_eq!(probe.fs_name, linux_fs_magic_name(magic));
        }
        #[cfg(not(target_os = "linux"))]
        {
            assert_eq!(probe.f_type, None);
            assert_eq!(probe.mode, FlatLoadMode::Warm);
        }
    }

    /// Staging slot that counts its own drop so tests can prove no slot is leaked.
    struct TrackedSlot {
        buf: Vec<u8>,
        drops: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    impl AsMut<[u8]> for TrackedSlot {
        fn as_mut(&mut self) -> &mut [u8] {
            &mut self.buf
        }
    }

    impl Drop for TrackedSlot {
        fn drop(&mut self) {
            self.drops.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }

    fn tracked_slots(
        count: usize,
        len: usize,
    ) -> (Vec<TrackedSlot>, std::sync::Arc<std::sync::atomic::AtomicUsize>) {
        let drops = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let slots = (0..count)
            .map(|_| TrackedSlot {
                buf: vec![0u8; len],
                drops: std::sync::Arc::clone(&drops),
            })
            .collect();
        (slots, drops)
    }

    fn synthetic_payload(len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| ((i.wrapping_mul(131) >> 5) ^ (i & 0xFF)) as u8)
            .collect()
    }

    #[test]
    fn network_ring_plan_defaults_bound_pinned_memory_and_honor_env_overrides() {
        let net = FlatStreamOptions::network_volume();
        let data_len = 22 * 1024 * 1024 * 1024usize;
        let plan = NetworkRingPlan::resolve_with(data_len, &net, |_| None);
        assert_eq!(plan.readers, 16);
        assert_eq!(plan.chunk_bytes, 8 * 1024 * 1024);
        assert_eq!(plan.ring_slots, 12);
        assert!(plan.fadvise_willneed);
        assert_eq!(plan.pinned_bytes(), 96 * 1024 * 1024);

        let env = |key: &str| match key {
            "QWEN4_Q4BIN_READERS" => Some("12".to_string()),
            "QWEN4_Q4BIN_CHUNK_MIB" => Some("4".to_string()),
            "QWEN4_Q4BIN_SLOTS" => Some("16".to_string()),
            "QWEN4_Q4BIN_FADVISE_WILLNEED" => Some("0".to_string()),
            _ => None,
        };
        let plan = NetworkRingPlan::resolve_with(data_len, &net, env);
        assert_eq!(plan.readers, 12);
        assert_eq!(plan.chunk_bytes, 4 * 1024 * 1024);
        assert_eq!(plan.ring_slots, 16);
        assert!(!plan.fadvise_willneed);

        // Unparseable values fall back to defaults; slots never exceed the chunk count.
        let junk = |_: &str| Some("lots".to_string());
        let small = NetworkRingPlan::resolve_with(3 * 1024 * 1024, &net, junk);
        assert_eq!(small.readers, 16);
        assert_eq!(small.chunk_bytes, 8 * 1024 * 1024);
        assert_eq!(small.ring_slots, 1);
        assert!(small.fadvise_willneed);

        // Auto preset resolving to the network path keeps the 8 MiB network chunk, not 16 MiB.
        let auto = FlatStreamOptions::for_mode(FlatLoadMode::Auto, false);
        let resolved = auto.resolve_against(FlatLoadMode::Network);
        assert_eq!(resolved, FlatStreamOptions::for_mode(FlatLoadMode::Network, false));
        assert_eq!(resolved.chunk_bytes, 8 * 1024 * 1024);
        // An explicit chunk override on the Auto preset still carries through resolution.
        let mut custom = auto;
        custom.chunk_bytes = 2 * 1024 * 1024;
        assert_eq!(custom.resolve_against(FlatLoadMode::Network).chunk_bytes, 2 * 1024 * 1024);
    }

    #[test]
    fn out_of_order_ring_delivers_late_chunk_zero_after_later_chunks_at_exact_offsets() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::time::{Duration, Instant};

        let chunk = 64 * 1024;
        let payload = synthetic_payload(4 * chunk);
        let (slots, drops) = tracked_slots(4, chunk);
        let delivered = AtomicUsize::new(0);
        let mut order = Vec::new();
        let mut reassembled = vec![0u8; payload.len()];

        stream_ring_out_of_order(
            slots,
            payload.len(),
            chunk,
            4,
            |_worker: usize, dst: &mut [u8], off: usize| {
                if off == 0 {
                    // Simulated slow FUSE round trip: chunk #0 waits until #1..#3 are consumed.
                    let deadline = Instant::now() + Duration::from_secs(10);
                    while delivered.load(Ordering::SeqCst) < 3 {
                        assert!(Instant::now() < deadline, "chunks 1..3 were stalled by chunk 0");
                        std::thread::sleep(Duration::from_millis(1));
                    }
                }
                dst.copy_from_slice(&payload[off..off + dst.len()]);
                Ok(())
            },
            |off, bytes| {
                order.push(off);
                reassembled[off..off + bytes.len()].copy_from_slice(bytes);
                delivered.fetch_add(1, Ordering::SeqCst);
                Ok(())
            },
        )
        .unwrap();

        assert_eq!(order.len(), 4);
        assert_eq!(*order.last().unwrap(), 0, "delayed chunk 0 must complete last");
        let mut sorted = order.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, vec![0, chunk, 2 * chunk, 3 * chunk]);
        assert_eq!(reassembled, payload);
        assert_eq!(drops.load(Ordering::SeqCst), 4, "every slot is released exactly once");
    }

    #[test]
    fn sequential_pipelined_partial_final_chunk_has_full_byte_parity_and_checksum() {
        let dir = std::env::temp_dir().join(format!(
            "qwen4_flat_img_partial_tail_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("partial.q4bin");

        let tensor_len = 9 * 1024 * 1024 + 12_345;
        let mut layout = FlatImageLayout::new();
        layout.reserve("w", tensor_len, vec![tensor_len], FlatDType::U8, 1.0);
        let mut buf = MmapHugeAnon::new(layout.padded_data_len()).unwrap();
        let payload = synthetic_payload(tensor_len);
        buf.as_mut_slice()[..tensor_len].copy_from_slice(&payload);
        let img = layout.finalize("partial-tail", buf).unwrap();
        img.save_atomic(&path).unwrap();
        let expected_full = img.data_slice().to_vec();
        drop(img);

        let hdr = read_flat_image_header(&path).unwrap();
        let data_len = hdr.data_len as usize;
        let chunk = 1024 * 1024;
        assert_ne!(data_len % chunk, 0, "final chunk must be partial");

        let mut opts = FlatStreamOptions::network_volume();
        opts.verify_checksum = true;
        opts.chunk_bytes = chunk;
        let mut reassembled = vec![0u8; data_len];
        let mut seen = Vec::new();
        let stats = stream_flat_payload_sequential_pipelined(
            &path,
            &hdr,
            opts,
            |len| Ok(vec![0u8; len]),
            |off, bytes| {
                seen.push((off, bytes.len()));
                reassembled[off..off + bytes.len()].copy_from_slice(bytes);
                Ok(())
            },
        )
        .unwrap();

        seen.sort_unstable();
        assert_eq!(seen.len(), data_len.div_ceil(chunk));
        assert_eq!(*seen.last().unwrap(), (data_len - data_len % chunk, data_len % chunk));
        assert_eq!(stats.bytes_loaded, data_len);
        assert_eq!(reassembled, expected_full, "full payload byte parity");
        assert_eq!(&reassembled[..tensor_len], &payload[..]);
        assert_eq!(
            compute_payload_checksum(&reassembled, &hdr.tensors),
            hdr.checksum_fnv1a64
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn out_of_order_ring_reader_and_consumer_errors_cancel_cleanly_without_slot_reuse() {
        use std::collections::HashSet;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let chunk = 16 * 1024;
        let num_chunks = 64;
        let payload = synthetic_payload(num_chunks * chunk);
        let slots_n = 4;
        let readers = 4;

        for fail_in_reader in [true, false] {
            let (slots, drops) = tracked_slots(slots_n, chunk);
            let reads = AtomicUsize::new(0);
            let in_flight: Mutex<HashSet<usize>> = Mutex::new(HashSet::new());
            let double_use = AtomicUsize::new(0);
            let mut delivered = 0usize;

            let res = stream_ring_out_of_order(
                slots,
                payload.len(),
                chunk,
                readers,
                |_worker: usize, dst: &mut [u8], off: usize| {
                    reads.fetch_add(1, Ordering::SeqCst);
                    if !in_flight.lock().unwrap().insert(dst.as_ptr() as usize) {
                        double_use.fetch_add(1, Ordering::SeqCst);
                    }
                    if fail_in_reader && off == 2 * chunk {
                        return Err(std::io::Error::other("injected FUSE read failure"));
                    }
                    dst.copy_from_slice(&payload[off..off + dst.len()]);
                    Ok(())
                },
                |off, bytes| {
                    in_flight.lock().unwrap().remove(&(bytes.as_ptr() as usize));
                    assert_eq!(bytes, &payload[off..off + bytes.len()]);
                    delivered += 1;
                    if !fail_in_reader && off == 3 * chunk {
                        return Err(WeightsError::InvalidFlatImage("injected upload failure".into()));
                    }
                    Ok(())
                },
            );

            if fail_in_reader {
                assert!(matches!(res, Err(WeightsError::Io(_))), "got {res:?}");
            } else {
                assert!(matches!(res, Err(WeightsError::InvalidFlatImage(_))), "got {res:?}");
            }
            assert_eq!(double_use.load(Ordering::SeqCst), 0, "a slot was handed out twice");
            let issued = reads.load(Ordering::SeqCst);
            assert!(
                issued < num_chunks / 2,
                "cancel must stop new reads (issued {issued} of {num_chunks})"
            );
            assert!(delivered < num_chunks);
            assert_eq!(drops.load(Ordering::SeqCst), slots_n, "every slot dropped exactly once");
        }
    }

    #[test]
    fn out_of_order_ring_gives_each_reader_thread_its_own_stable_worker_index() {
        use std::collections::HashMap;
        use std::thread::ThreadId;

        let chunk = 16 * 1024;
        let payload = synthetic_payload(64 * chunk);
        let (slots, _drops) = tracked_slots(6, chunk);
        let seen: Mutex<HashMap<ThreadId, usize>> = Mutex::new(HashMap::new());
        stream_ring_out_of_order(
            slots,
            payload.len(),
            chunk,
            6,
            |worker: usize, dst: &mut [u8], off: usize| {
                assert!(worker < 6, "worker index {worker} out of range");
                let prev = *seen
                    .lock()
                    .unwrap()
                    .entry(std::thread::current().id())
                    .or_insert(worker);
                assert_eq!(prev, worker, "a reader thread changed its worker index");
                dst.copy_from_slice(&payload[off..off + dst.len()]);
                Ok(())
            },
            |_, _| Ok(()),
        )
        .unwrap();
        let mut indices: Vec<usize> = seen.into_inner().unwrap().into_values().collect();
        indices.sort_unstable();
        let before = indices.len();
        indices.dedup();
        assert_eq!(indices.len(), before, "two reader threads shared a worker index");
    }

    #[test]
    fn should_evict_q4bin_page_cache_respects_ram_headroom_and_env_override() {
        const GIB: u64 = 1 << 30;
        let file = 22 * GIB;
        // Cloud RTX 5090 pod with 250 GiB free: keep the image warm for the next boot.
        assert!(!should_evict_q4bin_page_cache(file, Some(250 * GIB), None));
        // Exactly file + 32 GiB headroom is enough; one byte less is not.
        assert!(!should_evict_q4bin_page_cache(file, Some(file + 32 * GIB), None));
        assert!(should_evict_q4bin_page_cache(file, Some(file + 32 * GIB - 1), None));
        // GB10 unified memory under engine load, or unknown availability: keep trimming.
        assert!(should_evict_q4bin_page_cache(file, Some(40 * GIB), None));
        assert!(should_evict_q4bin_page_cache(file, None, None));
        // A huge file size saturates instead of overflowing the headroom sum.
        assert!(should_evict_q4bin_page_cache(u64::MAX - GIB, Some(u64::MAX - 1), None));
        // The env override wins in both directions; anything else falls back to the RAM rule.
        for force in ["1", "true", " true "] {
            assert!(should_evict_q4bin_page_cache(file, Some(250 * GIB), Some(force)));
        }
        for keep in ["0", "false"] {
            assert!(!should_evict_q4bin_page_cache(file, Some(1), Some(keep)));
            assert!(!should_evict_q4bin_page_cache(file, None, Some(keep)));
        }
        assert!(!should_evict_q4bin_page_cache(file, Some(250 * GIB), Some("maybe")));
        assert!(should_evict_q4bin_page_cache(file, None, Some("")));
        // On UMA (e.g. 128 GiB GB10), always evict even when MemAvailable looks large, unless
        // explicitly disabled by env override.
        assert!(should_evict_q4bin_page_cache_for_host(
            file,
            Some(128 * GIB),
            true,
            None
        ));
        assert!(!should_evict_q4bin_page_cache_for_host(
            file,
            Some(128 * GIB),
            true,
            Some("0")
        ));
    }

    #[test]
    fn parse_proc_meminfo_available_bytes_parses_linux_format() {
        let meminfo = "MemTotal:       263842772 kB\n\
                       MemFree:        201398112 kB\n\
                       MemAvailable:   251823916 kB\n\
                       Buffers:          123456 kB\n";
        assert_eq!(
            parse_proc_meminfo_available_bytes(meminfo),
            Some(251_823_916 * 1024)
        );
        // Old kernels without MemAvailable, malformed values, and foreign units are unknown.
        assert_eq!(
            parse_proc_meminfo_available_bytes("MemTotal: 1 kB\nMemFree: 1 kB\n"),
            None
        );
        assert_eq!(
            parse_proc_meminfo_available_bytes("MemAvailable: lots kB\n"),
            None
        );
        assert_eq!(
            parse_proc_meminfo_available_bytes("MemAvailable: 12 MB\n"),
            None
        );
        assert_eq!(parse_proc_meminfo_available_bytes(""), None);
    }
}
