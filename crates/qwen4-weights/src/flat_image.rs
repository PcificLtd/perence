use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, mpsc};
use std::time::Instant;

use memmap2::Mmap;
use serde::{Deserialize, Serialize};

use crate::WeightsError;
use crate::hugepages::{HUGE_PAGE_SIZE, advise_hugepages};

pub const FLAT_IMAGE_MAGIC: [u8; 8] = *b"Q4BIN001";
pub const FLAT_TENSOR_ALIGN: usize = 256;
pub const FLAT_DATA_ALIGN: usize = HUGE_PAGE_SIZE;
pub const DIRECT_IO_BLOCK_SIZE: usize = 4096;
const DIRECT_CHUNK_BYTES: usize = 16 * 1024 * 1024;
const SEQUENTIAL_DROP_TRAILING_BYTES: usize = 64 * 1024 * 1024;
const NETWORK_CHUNK_BYTES: usize = 8 * 1024 * 1024;
const NETWORK_RING_SLOTS: usize = 20;
const NETWORK_WILLNEED_LOOKAHEAD_CHUNKS: usize = 2;

pub const NETWORK_PARALLEL_READERS: usize = 16;

const PAGE_CACHE_KEEP_HEADROOM_BYTES: u64 = 32 << 30;

pub fn should_evict_q4bin_page_cache(
    file_bytes: u64,
    mem_available_bytes: Option<u64>,
    env_override: Option<&str>,
) -> bool {
    should_evict_q4bin_page_cache_for_host(file_bytes, mem_available_bytes, false, env_override)
}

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

impl FlatImageHeader {
    fn validate_tensor_bounds(&self) -> Result<(), WeightsError> {
        for meta in &self.tensors {
            let end = meta.offset.checked_add(meta.len).ok_or_else(|| {
                WeightsError::InvalidFlatImage(format!("tensor `{}` offset overflow", meta.name))
            })?;
            if end > self.data_len {
                return Err(WeightsError::TensorOutOfBounds {
                    name: meta.name.clone(),
                    end: end as usize,
                    file_len: self.data_len as usize,
                });
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct FlatLoadStats {
    pub mode: &'static str,
    pub bytes_loaded: usize,
    pub elapsed_ms: f64,
    pub gb_per_sec: f64,
    pub used_o_direct: bool,
    pub threads: usize,
}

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlatLoadMode {
    Auto,
    Direct,
    Warm,
    Network,
}

impl FlatLoadMode {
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

    pub fn resolve(self, path: &Path) -> Self {
        match self {
            Self::Auto => detect_flat_load_mode(path),
            explicit => explicit,
        }
    }
}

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlatFsProbe {
    pub f_type: Option<i64>,
    pub fs_name: &'static str,
    pub mode: FlatLoadMode,
}

impl FlatFsProbe {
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

pub fn probe_flat_filesystem(path: &Path) -> FlatFsProbe {
    let f_type = statfs_magic_with_parent(path);
    FlatFsProbe {
        f_type,
        fs_name: f_type.map_or("unavailable", linux_fs_magic_name),
        mode: f_type.map_or(FlatLoadMode::Warm, classify_linux_fs_magic),
    }
}

pub fn detect_flat_load_mode(path: &Path) -> FlatLoadMode {
    let probe = probe_flat_filesystem(path);
    tracing::info!(path = %path.display(), probe = %probe.describe(), "flat image filesystem probe");
    probe.mode
}

#[cfg(target_os = "linux")]
pub fn flat_image_is_mostly_cached(path: &Path) -> bool {
    File::open(path).is_ok_and(|file| file_is_mostly_cached(&file))
}

#[cfg(target_os = "linux")]
fn file_is_mostly_cached(file: &File) -> bool {
    const SAMPLES: usize = 64;
    let Ok(map) = memmap2::MmapOptions::new().map_raw_read_only(file) else { return false };
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if page_size <= 0 || map.len() < SAMPLES * page_size as usize {
        return false;
    }
    let page_size = page_size as usize;
    let pages = map.len() / page_size;
    let mut hits = 0;
    for i in 0..SAMPLES {
        let offset = ((2 * i + 1) * pages / (2 * SAMPLES)) * page_size;
        let mut status = 0u8;
        if unsafe { libc::mincore(map.as_ptr().add(offset).cast_mut().cast(), 1, &mut status) } != 0 {
            return false;
        }
        hits += usize::from(status & 1);
    }
    hits * 5 >= SAMPLES * 4
}

fn statfs_magic_with_parent(path: &Path) -> Option<i64> {
    #[cfg(target_os = "linux")]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;

        fn statfs_magic(p: &Path) -> Option<i64> {
            let c_path = CString::new(p.as_os_str().as_bytes()).ok()?;
            let mut st: libc::statfs = unsafe { std::mem::zeroed() };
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlatStreamOptions {
    pub threads: usize,
    pub use_o_direct: bool,
    pub verify_checksum: bool,
    pub sequential_read: bool,
    pub drop_page_cache_after_chunk: bool,
    pub chunk_bytes: usize,
    pub auto_detect: bool,
    pub parallel_readers: usize,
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
    pub fn with_unified_memory(mut self, unified_memory: bool) -> Self {
        self.unified_memory = unified_memory;
        if unified_memory {
            self.drop_page_cache_after_chunk = true;
        }
        self
    }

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

    pub fn for_mode_and_path(mode: FlatLoadMode, path: &Path, verify_checksum: bool) -> Self {
        Self::for_mode(mode.resolve(path), verify_checksum)
    }

    pub fn resolve_for_path(self, path: &Path) -> Self {
        if !self.auto_detect {
            return self;
        }
        self.resolve_against(detect_flat_load_mode(path))
    }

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NetworkRingPlan {
    pub readers: usize,
    pub chunk_bytes: usize,
    pub ring_slots: usize,
    pub fadvise_willneed: bool,
}

impl NetworkRingPlan {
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
    pub fn fast_serverless() -> Self {
        Self {
            threads: 16,
            use_o_direct: true,
            verify_checksum: false,
        }
    }

    pub fn network_volume() -> FlatStreamOptions {
        FlatStreamOptions::network_volume()
    }

    pub fn to_stream_options(self) -> FlatStreamOptions {
        FlatStreamOptions::from(self)
    }
}

#[derive(Debug)]
pub struct MmapHugeAnon {
    raw_ptr: NonNull<u8>,
    raw_len: usize,
    aligned_ptr: NonNull<u8>,
    len: usize,
}

unsafe impl Send for MmapHugeAnon {}
unsafe impl Sync for MmapHugeAnon {}

impl MmapHugeAnon {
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
        let raw_len = padded.checked_add(FLAT_DATA_ALIGN).ok_or_else(|| {
            WeightsError::InvalidHugePageAllocation("flat image over-allocation overflow".into())
        })?;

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
        unsafe { std::slice::from_raw_parts(self.aligned_ptr.as_ptr(), self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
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
        unsafe {
            let _ = libc::munmap(self.raw_ptr.as_ptr().cast::<libc::c_void>(), self.raw_len);
        }
    }
}

#[derive(Debug, Default)]
pub struct FlatImageLayout {
    tensors: Vec<FlatTensorMeta>,
    cursor: u64,
}

impl FlatImageLayout {
    pub fn new() -> Self {
        Self::default()
    }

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

    pub fn padded_data_len(&self) -> usize {
        let blk = DIRECT_IO_BLOCK_SIZE as u64;
        (self.cursor.max(blk).div_ceil(blk) * blk) as usize
    }

    pub fn tensors(&self) -> &[FlatTensorMeta] {
        &self.tensors
    }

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
        header.validate_tensor_bounds()?;
        Ok(FlatWeightImage::from_parts(header, FlatImageBacking::HugeAnon(backing), 0))
    }
}

#[derive(Debug)]
enum FlatImageBacking {
    HugeAnon(MmapHugeAnon),
    MmapFile(Mmap),
}

impl AsRef<[u8]> for FlatImageBacking {
    fn as_ref(&self) -> &[u8] {
        match self {
            Self::HugeAnon(buf) => buf.as_slice(),
            Self::MmapFile(map) => map,
        }
    }
}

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
    ) -> Self {
        let mut index = HashMap::with_capacity(header.tensors.len());
        for (i, meta) in header.tensors.iter().enumerate() {
            index.insert(meta.name.clone(), i);
        }
        Self {
            header,
            index,
            backing,
            data_offset_in_backing,
        }
    }

    pub fn header(&self) -> &FlatImageHeader {
        &self.header
    }

    pub fn data_len(&self) -> usize {
        self.header.data_len as usize
    }

    pub fn data_ptr(&self) -> *const u8 {
        self.data_slice().as_ptr()
    }

    pub fn data_slice(&self) -> &[u8] {
        let start = self.data_offset_in_backing;
        &self.backing.as_ref()[start..start + self.data_len()]
    }

    pub fn tensor_meta(&self, name: &str) -> Option<&FlatTensorMeta> {
        self.index.get(name).map(|&i| &self.header.tensors[i])
    }

    pub fn tensor_ptr(&self, name: &str) -> Result<(*const u8, &FlatTensorMeta), WeightsError> {
        let meta = self
            .tensor_meta(name)
            .ok_or_else(|| WeightsError::TensorNotFound(name.to_string()))?;
        let ptr = unsafe { self.data_ptr().add(meta.offset as usize) };
        Ok((ptr, meta))
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8], WeightsError> {
        let (ptr, meta) = self.tensor_ptr(name)?;
        Ok(unsafe { std::slice::from_raw_parts(ptr, meta.len as usize) })
    }

    pub fn save_atomic(&self, path: &Path) -> Result<u64, WeightsError> {
        save_flat_payload_atomic(&self.header, self.data_slice(), path)
    }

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

    pub fn load_direct_parallel_with_options(
        path: &Path,
        options: FlatLoadOptions,
    ) -> Result<(Self, FlatLoadStats), WeightsError> {
        let t0 = Instant::now();
        let header = read_flat_image_header(path)?;
        let data_offset = header.data_offset as usize;
        let data_len = header.data_len as usize;

        let mut backing = MmapHugeAnon::new(data_len)?;
        let (file, used_o_direct) = if options.use_o_direct {
            open_direct_or_fallback(path)?
        } else {
            (File::open(path)?, false)
        };
        let threads = options.threads.clamp(1, 32);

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

        let img = Self::from_parts(header, FlatImageBacking::HugeAnon(backing), 0);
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

    pub fn load_mmap_zero_copy(
        path: &Path,
        populate_threads: usize,
    ) -> Result<(Self, FlatLoadStats), WeightsError> {
        let t0 = Instant::now();
        let header = read_flat_image_header(path)?;
        let data_offset = header.data_offset as usize;
        let data_len = header.data_len as usize;

        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };

        #[cfg(target_os = "linux")]
        {
            let ptr = unsafe { mmap.as_ptr().add(data_offset) } as *mut libc::c_void;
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

        let img = Self::from_parts(header, FlatImageBacking::MmapFile(mmap), data_offset);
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

struct StagedImage<'a> {
    file: File,
    destination: &'a Path,
    temporary: Option<std::path::PathBuf>,
}

impl<'a> StagedImage<'a> {
    fn create(destination: &'a Path) -> Result<Self, WeightsError> {
        use std::os::unix::fs::OpenOptionsExt;

        static NEXT: AtomicUsize = AtomicUsize::new(0);
        if let Some(parent) = destination.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let name = destination.file_name().ok_or_else(|| {
            WeightsError::InvalidFlatImage("missing flat image file name".into())
        })?;
        for _ in 0..16 {
            let mut tmp = name.to_os_string();
            let seq = NEXT.fetch_add(1, Ordering::Relaxed);
            tmp.push(format!(".{}.{seq}.tmp", std::process::id()));
            let path = destination.with_file_name(tmp);
            match OpenOptions::new()
                .mode(0o600)
                .create_new(true)
                .read(true)
                .write(true)
                .open(&path)
            {
                Ok(file) => return Ok(Self {
                    file,
                    destination,
                    temporary: Some(path),
                }),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e.into()),
            }
        }
        Err(std::io::Error::from(std::io::ErrorKind::AlreadyExists).into())
    }

    fn current_temporary(&self) -> Option<&Path> {
        use std::os::unix::fs::MetadataExt;
        let path = self.temporary.as_deref()?;
        let actual = std::fs::symlink_metadata(path).ok()?;
        let expected = self.file.metadata().ok()?;
        (actual.dev() == expected.dev() && actual.ino() == expected.ino()).then_some(path)
    }

    fn publish(mut self, header: &FlatImageHeader, payload: &[u8]) -> Result<u64, WeightsError> {
        header.validate_tensor_bounds()?;
        if header.version != 1 || header.data_offset != FLAT_DATA_ALIGN as u64
            || header.data_len != payload.len() as u64
            || header.checksum_fnv1a64 != compute_payload_checksum(payload, &header.tensors)
        {
            return Err(WeightsError::InvalidFlatImage("inconsistent packed image header".into()));
        }
        let json = serde_json::to_vec(header)?;
        if json.len() > FLAT_DATA_ALIGN - 16 {
            return Err(WeightsError::InvalidFlatImage(format!(
                "serialized header ({} bytes) exceeds 2 MiB FLAT_DATA_ALIGN", json.len() + 16
            )));
        }
        self.file.write_all(&FLAT_IMAGE_MAGIC)?;
        self.file.write_all(&(json.len() as u64).to_le_bytes())?;
        self.file.write_all(&json)?;
        self.file.sync_data()?;
        self.install()?;
        Ok(header.data_offset + header.data_len)
    }

    fn install(mut self) -> Result<(), WeightsError> {
        let temporary = self.current_temporary().ok_or_else(|| {
            WeightsError::InvalidFlatImage("temporary weight image was replaced".into())
        })?;
        std::fs::rename(temporary, self.destination)?;
        self.temporary = None;
        Ok(())
    }
}

pub fn write_weight_cache_atomic(
    path: &Path,
    write: impl FnOnce(&mut dyn Write) -> std::io::Result<()>,
) -> Result<(), WeightsError> {
    let mut stage = StagedImage::create(path)?;
    {
        let mut out = std::io::BufWriter::new(&mut stage.file);
        write(&mut out)?;
        out.flush()?;
    }
    stage.install()
}

impl Drop for StagedImage<'_> {
    fn drop(&mut self) {
        if let Some(path) = self.current_temporary() {
            let _ = std::fs::remove_file(path);
        }
    }
}

enum PackStorage<'a> {
    Anonymous(MmapHugeAnon, Option<&'a Path>),
    Mapped(memmap2::MmapMut, StagedImage<'a>),
}

pub struct FlatPackBuffer<'a>(PackStorage<'a>);

#[cfg(any(target_os = "linux", test))]
const PREFAULT_WORKERS: usize = 4;

#[cfg(any(target_os = "linux", test))]
fn prefault_cpus(
    cpu: usize,
    allowed: &qwen4_core::thread_affinity::CpuSet,
    shared: &str,
) -> Option<qwen4_core::thread_affinity::CpuSet> {
    use qwen4_core::thread_affinity::{CpuSet, MAX_CPUS};
    let mut group = CpuSet::empty();
    for range in shared.trim().split(',') {
        let (low, high) = range.split_once('-').unwrap_or((range, range));
        let low = low.parse::<usize>().ok()?;
        let high = high.parse::<usize>().ok()?;
        if low > high || high >= MAX_CPUS {
            return None;
        }
        for member in low..=high {
            group.insert(member);
        }
    }
    let group = allowed.intersection(&group);
    (group.contains(cpu) && group.len() >= PREFAULT_WORKERS).then_some(group)
}

#[cfg(target_os = "linux")]
fn local_prefault_cpus() -> Option<qwen4_core::thread_affinity::CpuSet> {
    let cpu = usize::try_from(unsafe { libc::sched_getcpu() }).ok()?;
    let allowed = qwen4_core::thread_affinity::CpuSet::of_current_thread()?;
    let cache = format!("/sys/devices/system/cpu/cpu{cpu}/cache/index3");
    if std::fs::read_to_string(format!("{cache}/level")).ok()?.trim() != "3" {
        return None;
    }
    let list = std::fs::read_to_string(format!("{cache}/shared_cpu_list")).ok()?;
    prefault_cpus(cpu, &allowed, &list)
}

#[cfg(any(target_os = "linux", test))]
fn populate_pack_regions(
    len: usize,
    available: Option<usize>,
    populate: impl Fn(usize, usize) -> std::io::Result<()> + Sync,
) -> std::io::Result<bool> {
    if len < PREFAULT_WORKERS * FLAT_DATA_ALIGN
        || available.unwrap_or(0).saturating_sub(1 << 30) < len
    {
        return Ok(false);
    }
    #[cfg(target_os = "linux")]
    let cpus = local_prefault_cpus();
    #[cfg(target_os = "linux")]
    let local_workers = AtomicUsize::new(0);
    let stride = len.div_ceil(PREFAULT_WORKERS * FLAT_DATA_ALIGN) * FLAT_DATA_ALIGN;
    std::thread::scope(|scope| {
        let mut jobs = Vec::with_capacity(PREFAULT_WORKERS);
        let populate = &populate;
        for off in (0..len).step_by(stride) {
            let size = stride.min(len - off);
            #[cfg(target_os = "linux")]
            let (cpus, local_workers) = (&cpus, &local_workers);
            jobs.push(std::thread::Builder::new().spawn_scoped(scope, move || {
                #[cfg(target_os = "linux")]
                if cpus.as_ref().is_some_and(|set| set.apply_to_current_thread()) {
                    local_workers.fetch_add(1, Ordering::Relaxed);
                }
                populate(off, size)
            })?);
        }
        for job in jobs {
            job.join().map_err(|_| std::io::Error::other("image reservation worker panicked"))??;
        }
        #[cfg(target_os = "linux")]
        tracing::info!(
            local_workers = local_workers.load(Ordering::Relaxed),
            "reserved shared memory for packed weights"
        );
        Ok(true)
    })
}

#[cfg(target_os = "linux")]
fn reserve_pack_file(
    file: &File,
    map: &memmap2::MmapMut,
    available: Option<usize>,
) -> std::io::Result<()> {
    use std::os::fd::AsRawFd;
    let fd = file.as_raw_fd();
    let mut fs: libc::statfs = unsafe { std::mem::zeroed() };
    let tmpfs = unsafe { libc::fstatfs(fd, &mut fs) } == 0 && fs.f_type == libc::TMPFS_MAGIC;
    let populated = tmpfs && populate_pack_regions(map.len(), available, |off, len| {
        map.advise_range(memmap2::Advice::PopulateWrite, off, len)
    }).unwrap_or_else(|err| {
        tracing::warn!(error = %err, "retrying packed image reservation with posix_fallocate");
        false
    });
    let bytes = if populated { FLAT_DATA_ALIGN } else { FLAT_DATA_ALIGN + map.len() };
    let err = unsafe { libc::posix_fallocate(fd, 0, bytes as libc::off_t) };
    if err != 0 {
        return Err(std::io::Error::from_raw_os_error(err));
    }
    Ok(())
}

pub struct PublishedPack {
    backing: FlatImageBacking,
    reader: Option<File>,
}

impl AsRef<[u8]> for PublishedPack {
    fn as_ref(&self) -> &[u8] {
        self.backing.as_ref()
    }
}

impl PublishedPack {
    pub fn stream(
        self,
        staging: &mut [u8],
        workers: usize,
        copy: impl Fn(usize, usize, &[u8]) -> anyhow::Result<()> + Sync,
    ) -> anyhow::Result<()> {
        let Self { backing, reader } = self;
        let Some(file) = reader else {
            return stream_packed_payload(backing.as_ref(), staging, workers, copy);
        };
        let len = backing.as_ref().len();
        std::thread::scope(|scope| {
            let _release = std::thread::Builder::new().spawn_scoped(scope, move || drop(backing));
            stream_payload_with(len, staging, workers, |offset, slot| {
                file.read_exact_at(slot, (FLAT_DATA_ALIGN + offset) as u64)
            }, copy)
        })
    }
}

impl<'a> FlatPackBuffer<'a> {
    pub fn anonymous(data_len: usize, path: Option<&'a Path>) -> Result<Self, WeightsError> {
        Ok(Self(PackStorage::Anonymous(MmapHugeAnon::new(data_len)?, path)))
    }

    pub fn mapped(
        data_len: usize,
        path: &'a Path,
        available: Option<usize>,
    ) -> Result<Self, WeightsError> {
        let total = data_len.checked_add(FLAT_DATA_ALIGN)
            .filter(|&size| data_len != 0 && size <= isize::MAX as usize)
            .ok_or_else(|| WeightsError::InvalidFlatImage("invalid packed image size".into()))?;
        let stage = StagedImage::create(path)?;
        stage.file.set_len(total as u64)?;
        let map = unsafe {
            memmap2::MmapOptions::new()
                .offset(FLAT_DATA_ALIGN as u64)
                .len(data_len)
                .map_mut(&stage.file)?
        };
        #[cfg(target_os = "linux")]
        reserve_pack_file(&stage.file, &map, available)?;
        #[cfg(not(target_os = "linux"))]
        let _ = available;
        Ok(Self(PackStorage::Mapped(map, stage)))
    }

    pub fn payload_mut(&mut self) -> &mut [u8] {
        match &mut self.0 {
            PackStorage::Anonymous(buf, _) => buf.as_mut_slice(),
            PackStorage::Mapped(map, _) => map,
        }
    }

    pub fn publish(self, header: &FlatImageHeader) -> Result<PublishedPack, WeightsError> {
        match self.0 {
            PackStorage::Anonymous(buf, path) => {
                if let Some(path) = path {
                    save_flat_payload_atomic(header, buf.as_slice(), path)?;
                }
                Ok(PublishedPack { backing: FlatImageBacking::HugeAnon(buf), reader: None })
            }
            PackStorage::Mapped(map, stage) => {
                let read_only = map.make_read_only()?;
                let reader = stage.file.try_clone().ok();
                stage.publish(header, &read_only)?;
                Ok(PublishedPack { backing: FlatImageBacking::MmapFile(read_only), reader })
            }
        }
    }
}

pub fn save_flat_payload_atomic(
    header: &FlatImageHeader,
    payload: &[u8],
    path: &Path,
) -> Result<u64, WeightsError> {
    let stage = StagedImage::create(path)?;
    stage.file.set_len(FLAT_DATA_ALIGN as u64 + payload.len() as u64)?;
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
            let file_ref = &stage.file;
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
        return Err(WeightsError::Io(e));
    }
    stage.publish(header, payload)
}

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
                    let out = unsafe {
                        std::slice::from_raw_parts_mut((base_addr + start) as *mut u8, end - start)
                    };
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
        let file = File::open(path)?;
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

struct AbortOnPanic<'a, B>(&'a FreeStagingPool<B>);

impl<B> Drop for AbortOnPanic<'_, B> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.abort();
        }
    }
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
        let _guard = AbortOnPanic(&pool);
        let (ready_tx, ready_rx) =
            mpsc::channel::<Result<(usize, usize, usize, B), WeightsError>>();

        for _ in 0..ring_slots {
            let f_ref = &file;
            let pool_ref = &pool;
            let tx = ready_tx.clone();
            scope.spawn(move || {
                let _guard = AbortOnPanic(pool_ref);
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

pub trait FlatReadBuffer: Send {
    fn try_flat_buffer(&mut self) -> Result<&mut [u8], WeightsError>;
}

impl<B: AsMut<[u8]> + Send> FlatReadBuffer for B {
    fn try_flat_buffer(&mut self) -> Result<&mut [u8], WeightsError> {
        Ok(self.as_mut())
    }
}

fn staging_window(buffer: &mut impl FlatReadBuffer, len: usize) -> Result<&mut [u8], WeightsError> {
    buffer.try_flat_buffer()?.get_mut(..len).ok_or_else(|| {
        WeightsError::InvalidFlatImage("staging buffer shrank while reading payload".into())
    })
}

pub fn stream_flat_payload_sequential_pipelined<B, A, C>(
    path: &Path,
    header: &FlatImageHeader,
    options: impl Into<FlatStreamOptions>,
    mut alloc_buf: A,
    mut on_chunk_async: C,
) -> Result<FlatLoadStats, WeightsError>
where
    B: FlatReadBuffer,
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
        let slice = buf.try_flat_buffer()?;
        if slice.len() < buf_bytes {
            return Err(WeightsError::InvalidFlatImage(format!(
                "staging buffer length {} is smaller than required {buf_bytes}",
                slice.len()
            )));
        }
        staging_bufs.push(buf);
    }

    let advise_sequential = |file: &File| {
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::io::AsRawFd;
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
    let willneed_frontier = AtomicUsize::new(0);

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
            if let Some((adv_start, adv_end)) =
                claim_willneed_window(&willneed_frontier, ahead_start, ahead_end)
            {
                #[cfg(target_os = "linux")]
                {
                    use std::os::unix::io::AsRawFd;
                    unsafe {
                        let _ = libc::posix_fadvise(
                            file_ref.as_raw_fd(),
                            (data_offset + adv_start) as libc::off_t,
                            (adv_end - adv_start) as libc::off_t,
                            libc::POSIX_FADV_WILLNEED,
                        );
                    }
                }
                #[cfg(not(target_os = "linux"))]
                let _ = (adv_start, adv_end);
            }
        }
        file_ref.read_exact_at(dst, file_off as u64)
    };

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

fn stream_ring_out_of_order<B, R, C>(
    slots: Vec<B>,
    data_len: usize,
    chunk_bytes: usize,
    readers: usize,
    read_chunk: R,
    mut on_chunk: C,
) -> Result<(), WeightsError>
where
    B: FlatReadBuffer,
    R: Fn(usize, &mut [u8], usize) -> std::io::Result<()> + Sync,
    C: FnMut(usize, &[u8]) -> Result<(), WeightsError>,
{
    let num_chunks = data_len.div_ceil(chunk_bytes);
    let workers = readers.clamp(1, num_chunks.max(1));
    let pool = FreeStagingPool::new(slots);

    std::thread::scope(|scope| {
        let _guard = AbortOnPanic(&pool);
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(usize, usize, B), WeightsError>>();
        for worker in 0..workers {
            let tx = ready_tx.clone();
            let (pool, read_chunk) = (&pool, &read_chunk);
            std::thread::Builder::new().spawn_scoped(scope, move || {
                let _guard = AbortOnPanic(pool);
                while let Some((idx, mut buf)) = pool.claim_next(num_chunks) {
                    let off = idx * chunk_bytes;
                    let len = (data_len - off).min(chunk_bytes);
                    let read = staging_window(&mut buf, len).and_then(|bytes| {
                        read_chunk(worker, bytes, off).map_err(WeightsError::Io)
                    });
                    if let Err(e) = read {
                        pool.abort();
                        let _ = tx.send(Err(e));
                        return;
                    }
                    if tx.send(Ok((off, len, buf))).is_err() {
                        return;
                    }
                }
            }).inspect_err(|_| pool.abort())?;
        }
        drop(ready_tx);
        for delivered in 0..num_chunks {
            let (off, len, mut buf) = ready_rx.recv().map_err(|_| {
                WeightsError::InvalidFlatImage(format!(
                    "reader pool exited after {delivered} of {num_chunks} chunks"
                ))
            })??;
            staging_window(&mut buf, len)
                .and_then(|bytes| on_chunk(off, bytes))
                .inspect_err(|_| pool.abort())?;
            pool.recycle(buf);
        }
        Ok(())
    })
}

pub fn stream_flat_payload_pipelined<B, A, C>(
    path: &Path,
    header: &FlatImageHeader,
    options: impl Into<FlatStreamOptions>,
    mut alloc_buf: A,
    mut on_chunk_async: C,
) -> Result<FlatLoadStats, WeightsError>
where
    B: FlatReadBuffer,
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
        let slice = buf.try_flat_buffer()?;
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

    let mut checksum = options
        .verify_checksum
        .then(|| StreamingChecksumCollector::new(data_len));
    let read_len = if used_direct {
        data_len.checked_next_multiple_of(DIRECT_IO_BLOCK_SIZE)
            .ok_or_else(|| WeightsError::InvalidFlatImage("direct read length overflow".into()))?
    } else {
        data_len
    };
    let result = stream_ring_out_of_order(
        staging_bufs,
        read_len,
        chunk_bytes,
        ring_slots,
        |_, bytes, off| file.read_exact_at(bytes, (data_offset + off) as u64),
        |off, bytes| {
            let valid = &bytes[..bytes.len().min(data_len - off)];
            if let Some(ref mut collector) = checksum {
                collector.observe_chunk(off, valid);
            }
            on_chunk_async(off, valid)
        },
    );

    drop(file);
    if should_drop_full_file_page_cache(
        options.drop_page_cache_after_chunk,
        (data_offset + data_len) as u64,
        mem_available_bytes(),
        options.unified_memory,
        std::env::var("QWEN4_Q4BIN_EVICT_PAGE_CACHE").ok().as_deref(),
    ) {
        let _ = drop_file_page_cache(path);
    }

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

fn claim_willneed_window(
    frontier: &AtomicUsize,
    ahead_start: usize,
    ahead_end: usize,
) -> Option<(usize, usize)> {
    if ahead_start >= ahead_end {
        return None;
    }
    let mut prev = frontier.load(Ordering::Relaxed);
    loop {
        if ahead_end <= prev {
            return None;
        }
        match frontier.compare_exchange_weak(
            prev,
            ahead_end,
            Ordering::AcqRel,
            Ordering::Relaxed,
        ) {
            Ok(_) => return Some((prev.max(ahead_start), ahead_end)),
            Err(observed) => prev = observed,
        }
    }
}

fn should_drop_full_file_page_cache(
    drop_page_cache_after_chunk: bool,
    file_bytes: u64,
    mem_available_bytes: Option<u64>,
    unified_memory: bool,
    env_override: Option<&str>,
) -> bool {
    drop_page_cache_after_chunk
        && should_evict_q4bin_page_cache_for_host(
            file_bytes,
            mem_available_bytes,
            unified_memory,
            env_override,
        )
}

pub fn drop_file_page_cache(path: &Path) -> Result<(), WeightsError> {
    let file = File::open(path)?;
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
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

struct ShardSource {
    buffered: File,
    direct: Option<File>,
    len: u64,
}

impl ShardSource {
    fn open(path: &Path, mode: FlatLoadMode, buffered: File) -> Result<Self, WeightsError> {
        #[cfg(target_os = "linux")]
        let direct = if mode.resolve(path) == FlatLoadMode::Direct
            && (mode != FlatLoadMode::Auto || !file_is_mostly_cached(&buffered))
        {
            use std::os::fd::AsRawFd;
            use std::os::unix::fs::OpenOptionsExt;
            OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_DIRECT)
                .open(format!("/proc/self/fd/{}", buffered.as_raw_fd()))
                .ok()
        } else {
            None
        };
        #[cfg(not(target_os = "linux"))]
        let direct = {
            let _ = (path, mode);
            None
        };
        let len = buffered.metadata()?.len();
        Ok(Self { buffered, direct, len })
    }

    fn read<'a>(&self, offset: u64, len: usize, slot: &'a mut [u8]) -> std::io::Result<&'a [u8]> {
        if let Some(direct) = &self.direct {
            let head = offset as usize % DIRECT_IO_BLOCK_SIZE;
            let start = slot.as_ptr().align_offset(DIRECT_IO_BLOCK_SIZE);
            let needed = head + len;
            let aligned = needed.next_multiple_of(DIRECT_IO_BLOCK_SIZE);
            let result = direct.read_at(&mut slot[start..start + aligned], offset - head as u64);
            match result {
                Ok(got) if got >= needed => return Ok(&slot[start + head..start + needed]),
                Ok(_) => {}
                Err(err) if matches!(err.kind(), std::io::ErrorKind::InvalidInput
                    | std::io::ErrorKind::Interrupted | std::io::ErrorKind::Unsupported) => {}
                Err(err) => return Err(err),
            }
        }
        self.buffered.read_exact_at(&mut slot[..len], offset)?;
        Ok(&slot[..len])
    }
}

struct ShardChunk {
    src: usize,
    offset: u64,
    len: usize,
    dst: usize,
}

pub struct ShardUploadPlan {
    sources: Vec<ShardSource>,
    chunks: Vec<ShardChunk>,
    shard_offsets: Vec<usize>,
    data_bytes: usize,
    stride: usize,
    workers: usize,
}

impl ShardUploadPlan {
    pub fn open(
        spans: &[(std::path::PathBuf, u64, usize)],
        mode: FlatLoadMode,
    ) -> Result<Self, WeightsError> {
        Self::open_reusing(spans, mode, 0, 0)
    }

    pub fn open_reusing(
        spans: &[(std::path::PathBuf, u64, usize)],
        mode: FlatLoadMode,
        reusable_bytes: usize,
        preferred_readers: usize,
    ) -> Result<Self, WeightsError> {
        Self::from_files(spans, mode, reusable_bytes, preferred_readers, |path| File::open(path))
    }

    pub(crate) fn from_files(
        spans: &[(std::path::PathBuf, u64, usize)],
        mode: FlatLoadMode,
        reusable_bytes: usize,
        preferred_readers: usize,
        open: impl Fn(&Path) -> std::io::Result<File>,
    ) -> Result<Self, WeightsError> {
        if spans.is_empty() {
            return Err(WeightsError::InvalidEngramTable("no shard spans".into()));
        }
        let mut indices = HashMap::new();
        let mut sources = Vec::new();
        let mut shard_offsets = Vec::with_capacity(spans.len());
        let mut data_bytes = 0usize;
        let mut max_len = 0;
        for (path, offset, len) in spans {
            if let std::collections::hash_map::Entry::Vacant(entry) = indices.entry(path) {
                entry.insert(sources.len());
                sources.push(ShardSource::open(path, mode, open(path)?)?);
            }
            let limit = sources[indices[path]].len;
            if *len == 0 || offset.checked_add(*len as u64).is_none_or(|end| end > limit) {
                return Err(WeightsError::InvalidEngramTable(format!(
                    "invalid span at {offset} with length {len} in {}", path.display()
                )));
            }
            shard_offsets.push(data_bytes);
            data_bytes = data_bytes.checked_add(*len).ok_or_else(|| {
                WeightsError::InvalidEngramTable("shard upload length overflow".into())
            })?;
            max_len = max_len.max(*len);
        }
        let direct = sources.iter().any(|s| s.direct.is_some());
        let padding = if direct { 3 * DIRECT_IO_BLOCK_SIZE } else { 0 };
        let (chunk_bytes, readers) = if let Some(width) = reusable_bytes.checked_div(preferred_readers)
            && preferred_readers <= NVME_PARALLEL_READERS
            && width * preferred_readers == reusable_bytes
            && (HUGE_PAGE_SIZE..=2 * DIRECT_CHUNK_BYTES).contains(&width)
            && width.is_multiple_of(DIRECT_IO_BLOCK_SIZE)
            && data_bytes >= reusable_bytes && max_len >= width
        {
            (width - padding, preferred_readers)
        } else if direct {
            (8 * 1024 * 1024, NVME_PARALLEL_READERS)
        } else {
            let cpus = std::thread::available_parallelism().map_or(1, usize::from);
            (2 * 1024 * 1024, cpus.clamp(2, 12))
        };
        let mut chunks = Vec::new();
        for ((path, offset, len), &base) in spans.iter().zip(&shard_offsets) {
            let src = indices[path];
            for pos in (0..*len).step_by(chunk_bytes) {
                chunks.push(ShardChunk {
                    src,
                    offset: offset + pos as u64,
                    len: (len - pos).min(chunk_bytes),
                    dst: base + pos,
                });
            }
        }
        let workers = readers.min(chunks.len());
        let stride = max_len.min(chunk_bytes) + padding;
        Ok(Self { sources, chunks, shard_offsets, data_bytes, stride, workers })
    }

    pub fn shard_offsets(&self) -> &[usize] {
        &self.shard_offsets
    }

    pub fn data_bytes(&self) -> usize {
        self.data_bytes
    }

    pub fn workers(&self) -> usize {
        self.workers
    }

    pub fn staging_bytes(&self) -> usize {
        self.stride * self.workers
    }

    pub fn stream(
        &self,
        staging: &mut [u8],
        copy: impl Fn(usize, usize, &[u8]) -> anyhow::Result<()> + Sync,
    ) -> anyhow::Result<()> {
        let slots = staging.get_mut(..self.staging_bytes()).ok_or_else(|| {
            WeightsError::InvalidEngramTable("shard upload staging buffer too small".into())
        })?;
        stream_staged(slots, self.stride, self.chunks.len(), |worker, index, slot| {
            let chunk = &self.chunks[index];
            let bytes = self.sources[chunk.src].read(chunk.offset, chunk.len, slot)?;
            copy(worker, chunk.dst, bytes)
        })
    }
}

pub fn stream_packed_payload(
    payload: &[u8],
    staging: &mut [u8],
    workers: usize,
    copy: impl Fn(usize, usize, &[u8]) -> anyhow::Result<()> + Sync,
) -> anyhow::Result<()> {
    stream_payload_with(payload.len(), staging, workers, |offset, slot| {
        slot.copy_from_slice(&payload[offset..offset + slot.len()]);
        Ok(())
    }, copy)
}

fn stream_payload_with(
    bytes: usize,
    staging: &mut [u8],
    workers: usize,
    read: impl Fn(usize, &mut [u8]) -> std::io::Result<()> + Sync,
    copy: impl Fn(usize, usize, &[u8]) -> anyhow::Result<()> + Sync,
) -> anyhow::Result<()> {
    if bytes == 0 || staging.is_empty() || !(1..=NVME_PARALLEL_READERS).contains(&workers)
        || !staging.len().is_multiple_of(workers)
    {
        anyhow::bail!("invalid packed payload or staging buffer dimensions");
    }
    let stride = staging.len() / workers;
    stream_staged(staging, stride, bytes.div_ceil(stride), |worker, index, slot| {
        let offset = index * stride;
        let chunk = &mut slot[..stride.min(bytes - offset)];
        read(offset, chunk)?;
        copy(worker, offset, chunk)
    })
}

fn stream_staged(
    slots: &mut [u8],
    stride: usize,
    chunks: usize,
    transfer: impl Fn(usize, usize, &mut [u8]) -> anyhow::Result<()> + Sync,
) -> anyhow::Result<()> {
    let next = AtomicUsize::new(0);
    let result = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(slots.len() / stride);
        for (worker, slot) in slots.chunks_exact_mut(stride).enumerate() {
            let (next, transfer) = (&next, &transfer);
            let job = std::thread::Builder::new().spawn_scoped(scope, move || {
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    if index >= chunks {
                        return Ok(());
                    }
                    if let Err(e) = transfer(worker, index, slot) {
                        next.store(chunks, Ordering::Relaxed);
                        return Err(e);
                    }
                }
            });
            match job {
                Ok(handle) => handles.push(handle),
                Err(err) => {
                    next.store(chunks, Ordering::Relaxed);
                    return Err(err.into());
                }
            }
        }
        let mut result = Ok(());
        for handle in handles {
            result = result.and(handle.join().unwrap_or_else(|_| {
                Err(anyhow::anyhow!("staging worker panicked"))
            }));
        }
        result
    });
    if result.is_err() {
        slots.fill(0);
    }
    result
}

pub fn read_flat_image_header(path: &Path) -> Result<FlatImageHeader, WeightsError> {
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
    if header_len == 0 || header_len > FLAT_DATA_ALIGN.min(file_len) - 16 {
        return Err(WeightsError::InvalidFlatImage(format!(
            "invalid Q4BIN header length {header_len}"
        )));
    }
    let mut hdr_bytes = vec![0u8; header_len];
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
    let end = header.data_offset.checked_add(header.data_len)
        .ok_or_else(|| WeightsError::InvalidFlatImage("payload length overflow".into()))?;
    if end > file_len as u64 {
        return Err(WeightsError::InvalidFlatImage(format!(
            "file length {file_len} < header data end {end}"
        )));
    }
    header.validate_tensor_bounds()?;
    Ok(header)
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
    use std::io::{Seek, SeekFrom};


    #[test]
    fn staged_prefaults_cover_the_whole_payload_once_and_obey_memory_headroom() {
        use std::ops::Range;
        let size = (21usize << 30) + 4096;
        let ranges = Mutex::new(Vec::<Range<usize>>::new());
        let record = |off: usize, len| {
            ranges.lock().unwrap().push(off..off + len);
            Ok(())
        };
        for available in [None, Some(0), Some(size), Some(size + (1 << 30) - 1)] {
            assert!(!populate_pack_regions(size, available, record).unwrap());
        }
        assert!(!populate_pack_regions(4096, Some(usize::MAX), record).unwrap());
        assert!(ranges.lock().unwrap().is_empty());
        assert!(populate_pack_regions(size, Some(size + (1 << 30)), record).unwrap());
        let mut regions = ranges.into_inner().unwrap();
        regions.sort_by_key(|r| r.start);
        assert_eq!(regions.len(), 4);
        let mut next = 0;
        for region in regions {
            assert_eq!(region.start, next);
            assert!(region.start.is_multiple_of(FLAT_DATA_ALIGN));
            assert!(!region.is_empty());
            next = region.end;
        }
        assert_eq!(next, size);
    }

    #[test]
    fn failed_prefault_joins_all_workers_and_propagates_the_errno_before_fallback() {
        for code in [libc::EINVAL, libc::ENOMEM, libc::ENOSPC, libc::EIO] {
            let finished = AtomicUsize::new(0);
            let result = populate_pack_regions(1 << 30, Some(usize::MAX), |off, _| {
                if off == 0 {
                    return Err(std::io::Error::from_raw_os_error(code));
                }
                finished.fetch_add(1, Ordering::Relaxed);
                Ok(())
            });
            assert_eq!(result.unwrap_err().raw_os_error(), Some(code));
            assert_eq!(finished.load(Ordering::Relaxed), 3);
        }
    }


    #[test]
    fn prefault_workers_never_leave_the_allowed_cpus_or_rely_on_missing_cache_topology() {
        use qwen4_core::thread_affinity::CpuSet;
        let allowed = CpuSet::from_cpus([5, 56, 59, 62, 184, 185, 200]);
        assert_eq!(
            prefault_cpus(184, &allowed, "56-63,184-191\n"),
            Some(CpuSet::from_cpus([56, 59, 62, 184, 185])),
        );
        assert_eq!(
            prefault_cpus(56, &allowed, "56,59,62,184"),
            Some(CpuSet::from_cpus([56, 59, 62, 184])),
        );
        for invalid in [
            "", "56-63", "0-99999999", "56,,59,62,184", "62-56,184-191",
            "56-63,184-191a", "56-63,184-191,1024", "56,56,56,56",
        ] {
            assert!(prefault_cpus(56, &allowed, invalid).is_none(), "{invalid}");
        }
        assert!(prefault_cpus(5, &allowed, "56-63,184-191").is_none());
        assert!(prefault_cpus(57, &allowed, "56-63,184-191").is_none());
        assert!(prefault_cpus(56, &CpuSet::empty(), "56-63,184-191").is_none());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn prefault_workers_leave_the_loading_thread_affinity_unchanged() {
        use qwen4_core::thread_affinity::CpuSet;
        let before = CpuSet::of_current_thread();
        let parent = std::thread::current().id();
        let count = AtomicUsize::new(0);
        assert!(populate_pack_regions(1 << 30, Some(usize::MAX), |_, _| {
            assert_ne!(std::thread::current().id(), parent);
            if let (Some(parent_mask), Some(worker)) = (&before, CpuSet::of_current_thread()) {
                assert_eq!(worker.intersection(parent_mask), worker);
            }
            count.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }).unwrap());
        assert_eq!(count.load(Ordering::Relaxed), 4);
        assert_eq!(before, CpuSet::of_current_thread());
    }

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

        let (reloaded_direct, stats_d) = FlatWeightImage::load_direct_parallel(&path, 4).unwrap();
        assert_eq!((reloaded_direct.data_ptr() as usize) % FLAT_DATA_ALIGN, 0);
        assert_eq!(reloaded_direct.tensor_bytes("layer0.w").unwrap(), &data_a[..]);
        assert_eq!(reloaded_direct.tensor_bytes("layer0.sc").unwrap(), &data_b[..]);
        assert_eq!(reloaded_direct.tensor_meta("layer0.sc").unwrap().tensor_scale, 0.25);
        assert!(stats_d.bytes_loaded >= data_a.len() + data_b.len());

        for pop in [0usize, 4usize] {
            let (reloaded_mm, _stats_m) = FlatWeightImage::load_mmap_zero_copy(&path, pop).unwrap();
            assert_eq!(reloaded_mm.tensor_bytes("layer0.w").unwrap(), &data_a[..]);
            assert_eq!(reloaded_mm.tensor_bytes("layer0.sc").unwrap(), &data_b[..]);
        }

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

        let mut f = OpenOptions::new().read(true).write(true).open(&path).unwrap();
        f.seek(SeekFrom::Start(FLAT_DATA_ALIGN as u64 + 10)).unwrap();
        f.write_all(&[0xA5]).unwrap();
        drop(f);

        assert!(matches!(
            FlatWeightImage::load_direct_parallel_with_options(&path, def),
            Err(WeightsError::InvalidFlatImage(_))
        ));

        let (reloaded, stats) =
            FlatWeightImage::load_direct_parallel_with_options(&path, fast).unwrap();
        assert_eq!(stats.bytes_loaded, 8192);
        assert_eq!(reloaded.tensor_bytes("w").unwrap()[10], 0xA5);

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

        for sub_block in 0..4 {
            let r = sub_block * 32;
            for c in 0..4 {
                assert_eq!(swizzled[sub_block * 4 + c], scales[r * scale_cols + c]);
            }
        }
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

        let r2 = 130usize;
        let c2 = 5usize;
        let scales2: Vec<u8> = (0..(r2 * c2)).map(|i| ((i * 19 + 5) % 251 + 1) as u8).collect();
        let sw2 = swizzle_nvfp4_scales_128x4(&scales2, r2, c2).unwrap();
        assert_eq!(sw2.len(), 256 * 8);
        let non_zero_count = sw2.iter().filter(|&&b| b != 0).count();
        assert_eq!(non_zero_count, r2 * c2);
        assert_eq!(unswizzle_nvfp4_scales_128x4(&sw2, r2, c2).unwrap(), scales2);

        let r3 = 2048usize;
        let c3 = 128usize;
        let scales3: Vec<u8> = (0..(r3 * c3)).map(|i| ((i * 13 + 7) & 0xFF) as u8).collect();
        let sw3 = swizzle_nvfp4_scales_128x4(&scales3, r3, c3).unwrap();
        assert_eq!(sw3.len(), r3 * c3);
        assert_eq!(unswizzle_nvfp4_scales_128x4(&sw3, r3, c3).unwrap(), scales3);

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
        assert_eq!(FlatLoadMode::parse_mode("auto"), Some(FlatLoadMode::Auto));
        assert_eq!(FlatLoadMode::parse_mode("AUTO"), Some(FlatLoadMode::Auto));
        assert_eq!(FlatLoadMode::Auto.as_str(), "auto");
        assert_eq!(FlatLoadMode::parse_mode("direct"), Some(FlatLoadMode::Direct));
        assert_eq!(FlatLoadMode::parse_mode("warm"), Some(FlatLoadMode::Warm));
        assert_eq!(FlatLoadMode::parse_mode("network"), Some(FlatLoadMode::Network));

        for local_magic in [
            0xef53_i64,
            0x5846_5342_i64,
            0x794c_7630_i64,
            0x9123_683e_i64,
        ] {
            assert_eq!(
                classify_linux_fs_magic(local_magic),
                FlatLoadMode::Direct,
                "local fs magic {local_magic:#x} must select Direct"
            );
        }
        assert_eq!(
            classify_linux_fs_magic(0x0102_1994_i64),
            FlatLoadMode::Warm,
            "tmpfs does not support O_DIRECT and must route to Warm"
        );
        for net_magic in [
            0x6573_5546_i64,
            0x6969_i64,
            0xfe53_4d42_i64,
            0x00c3_6400_i64,
            0x0bd0_0bd0_i64,
            0x0102_1997_i64,
        ] {
            assert_eq!(
                classify_linux_fs_magic(net_magic),
                FlatLoadMode::Network,
                "network fs magic {net_magic:#x} must select Network"
            );
        }
        assert_eq!(classify_linux_fs_magic(0x1234_5678), FlatLoadMode::Warm);

        let tmp_dir = std::env::temp_dir();
        let detected = detect_flat_load_mode(&tmp_dir);
        assert_ne!(detected, FlatLoadMode::Auto);
        #[cfg(not(target_os = "linux"))]
        assert_eq!(detected, FlatLoadMode::Warm);

        assert_eq!(FlatLoadMode::Auto.resolve(&tmp_dir), detected);
        assert_eq!(FlatLoadMode::Direct.resolve(&tmp_dir), FlatLoadMode::Direct);
        assert_eq!(FlatLoadMode::Warm.resolve(&tmp_dir), FlatLoadMode::Warm);
        assert_eq!(FlatLoadMode::Network.resolve(&tmp_dir), FlatLoadMode::Network);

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
        assert_eq!(plan.ring_slots, 20);
        assert!(plan.fadvise_willneed);
        assert_eq!(plan.pinned_bytes(), 160 * 1024 * 1024);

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

        let junk = |_: &str| Some("lots".to_string());
        let small = NetworkRingPlan::resolve_with(3 * 1024 * 1024, &net, junk);
        assert_eq!(small.readers, 16);
        assert_eq!(small.chunk_bytes, 8 * 1024 * 1024);
        assert_eq!(small.ring_slots, 1);
        assert!(small.fadvise_willneed);

        let auto = FlatStreamOptions::for_mode(FlatLoadMode::Auto, false);
        let resolved = auto.resolve_against(FlatLoadMode::Network);
        assert_eq!(resolved, FlatStreamOptions::for_mode(FlatLoadMode::Network, false));
        assert_eq!(resolved.chunk_bytes, 8 * 1024 * 1024);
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
        assert!(!should_evict_q4bin_page_cache(file, Some(250 * GIB), None));
        assert!(!should_evict_q4bin_page_cache(file, Some(file + 32 * GIB), None));
        assert!(should_evict_q4bin_page_cache(file, Some(file + 32 * GIB - 1), None));
        assert!(should_evict_q4bin_page_cache(file, Some(40 * GIB), None));
        assert!(should_evict_q4bin_page_cache(file, None, None));
        assert!(should_evict_q4bin_page_cache(u64::MAX - GIB, Some(u64::MAX - 1), None));
        for force in ["1", "true", " true "] {
            assert!(should_evict_q4bin_page_cache(file, Some(250 * GIB), Some(force)));
        }
        for keep in ["0", "false"] {
            assert!(!should_evict_q4bin_page_cache(file, Some(1), Some(keep)));
            assert!(!should_evict_q4bin_page_cache(file, None, Some(keep)));
        }
        assert!(!should_evict_q4bin_page_cache(file, Some(250 * GIB), Some("maybe")));
        assert!(should_evict_q4bin_page_cache(file, None, Some("")));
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

    #[test]
    fn network_ring_slots_cover_all_parallel_readers_without_stalling() {
        let net = FlatStreamOptions::network_volume();
        let data_len = 22 * 1024 * 1024 * 1024usize;
        let plan = NetworkRingPlan::resolve_with(data_len, &net, |_| None);
        assert!(
            plan.ring_slots >= plan.readers + 4,
            "ring_slots ({}) must leave 4 queued slots above readers ({})",
            plan.ring_slots,
            plan.readers
        );
    }

    #[test]
    fn global_willneed_frontier_deduplicates_overlapping_lookahead_windows() {
        let frontier = AtomicUsize::new(0);
        assert_eq!(
            claim_willneed_window(&frontier, 8, 24),
            Some((8, 24))
        );
        assert_eq!(
            claim_willneed_window(&frontier, 16, 32),
            Some((24, 32))
        );
        assert_eq!(claim_willneed_window(&frontier, 0, 16), None);
        assert_eq!(claim_willneed_window(&frontier, 24, 32), None);
        assert_eq!(claim_willneed_window(&frontier, 40, 40), None);
    }

    #[test]
    fn should_drop_full_file_page_cache_respects_uma_and_env_override() {
        let file = 22 * 1024 * 1024 * 1024u64;
        assert!(!should_drop_full_file_page_cache(
            true,
            file,
            Some(64 * 1024 * 1024 * 1024),
            true,
            Some("0"),
        ));
        assert!(should_drop_full_file_page_cache(
            true,
            file,
            Some(128 * 1024 * 1024 * 1024),
            true,
            None,
        ));
        assert!(!should_drop_full_file_page_cache(
            true,
            file,
            Some(96 * 1024 * 1024 * 1024),
            false,
            None,
        ));
        assert!(!should_drop_full_file_page_cache(
            false,
            file,
            None,
            true,
            Some("1"),
        ));
    }
}
