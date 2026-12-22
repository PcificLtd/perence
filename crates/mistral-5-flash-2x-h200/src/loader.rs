use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::collections::VecDeque;
use std::fmt;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub use crate::contracts::ReadBackendStats;
use anyhow::{Context, Result, anyhow, bail, ensure};

use crate::contracts::{BootTemperature, BootTimingReport, ProgressiveReadyState};
use crate::host_runtime::{advise_hugepage, set_numa_mempolicy};
use crate::model_config::TensorGroup;
use crate::ncbin::{self, NcbinManifest};

pub const BOOT_ALIGNMENT: usize = 2 * 1024 * 1024;
pub const DIRECT_ALIGNMENT: u64 = 4_096;
pub const DEFAULT_IO_URING_DEPTH: usize = 32;
const STATE_MASK: u64 = 0b111;
const MAX_GENERATION: u64 = u64::MAX >> 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilesystemKind {
    Ext4,
    Xfs,
    Tmpfs,
    Fuse,
    Nfs,
    Other(i64),
}

impl FilesystemKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ext4 => "ext4",
            Self::Xfs => "xfs",
            Self::Tmpfs => "tmpfs",
            Self::Fuse => "fuse",
            Self::Nfs => "nfs",
            Self::Other(_) => "other",
        }
    }

    pub const fn prefers_direct_io(self) -> bool {
        matches!(self, Self::Ext4 | Self::Xfs)
    }

    pub const fn is_warm_zero_copy(self) -> bool {
        matches!(self, Self::Tmpfs)
    }

    pub const fn is_network_or_fuse(self) -> bool {
        matches!(self, Self::Fuse | Self::Nfs)
    }
}

pub fn readers_from_env() -> Option<usize> {
    std::env::var("FLASH422B_READERS")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|&parsed| parsed > 0)
        .map(|parsed| parsed.min(64))
}

pub fn recommended_readers() -> usize {
    if let Some(parsed) = readers_from_env() {
        return parsed;
    }
    std::thread::available_parallelism()
        .map(|count| count.get().clamp(16, 24))
        .unwrap_or(16)
}

#[cfg(target_os = "linux")]
pub fn classify_filesystem(path: &Path) -> Result<FilesystemKind> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    const EXT4_SUPER_MAGIC: i64 = 0xef53;
    const XFS_SUPER_MAGIC: i64 = 0x5846_5342;
    const TMPFS_MAGIC: i64 = 0x0102_1994;
    const RAMFS_MAGIC: i64 = 0x8584_58f6;
    const FUSE_SUPER_MAGIC: i64 = 0x6573_5546;
    const NFS_SUPER_MAGIC: i64 = 0x6969;

    let c_path = CString::new(path.as_os_str().as_bytes()).context("invalid path bytes")?;
    let mut stat: libc::statfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statfs(c_path.as_ptr(), &mut stat) } != 0 {
        return Err(std::io::Error::last_os_error()).context("statfs failed");
    }
    let magic = stat.f_type as i64;
    Ok(match magic {
        EXT4_SUPER_MAGIC => FilesystemKind::Ext4,
        XFS_SUPER_MAGIC => FilesystemKind::Xfs,
        TMPFS_MAGIC | RAMFS_MAGIC => FilesystemKind::Tmpfs,
        FUSE_SUPER_MAGIC => FilesystemKind::Fuse,
        NFS_SUPER_MAGIC => FilesystemKind::Nfs,
        other => FilesystemKind::Other(other),
    })
}

#[cfg(not(target_os = "linux"))]
pub fn classify_filesystem(_path: &Path) -> Result<FilesystemKind> {
    Ok(FilesystemKind::Other(0))
}

#[cfg(target_os = "linux")]
pub fn fadvise_willneed(file: &File, offset: u64, len: u64) {
    use std::os::fd::AsRawFd;

    let _ = unsafe {
        libc::posix_fadvise(
            file.as_raw_fd(),
            offset as libc::off_t,
            len as libc::off_t,
            libc::POSIX_FADV_WILLNEED,
        )
    };
}

#[cfg(not(target_os = "linux"))]
pub fn fadvise_willneed(_file: &File, _offset: u64, _len: u64) {}

#[cfg(target_os = "linux")]
pub fn fadvise_dontneed(file: &File, offset: u64, len: u64) {
    use std::os::fd::AsRawFd;

    let _ = unsafe {
        libc::posix_fadvise(
            file.as_raw_fd(),
            offset as libc::off_t,
            len as libc::off_t,
            libc::POSIX_FADV_DONTNEED,
        )
    };
}

#[cfg(not(target_os = "linux"))]
pub fn fadvise_dontneed(_file: &File, _offset: u64, _len: u64) {}

#[cfg(target_os = "linux")]
fn fadvise_sequential(file: &File) {
    use std::os::fd::AsRawFd;

    let _ = unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_SEQUENTIAL) };
}

#[cfg(not(target_os = "linux"))]
fn fadvise_sequential(_file: &File) {}

#[cfg(target_os = "linux")]
fn populate_arena_pages(ptr: *mut u8, len: usize) {
    const MADV_POPULATE_WRITE: libc::c_int = 23;
    if unsafe { libc::madvise(ptr.cast(), len, MADV_POPULATE_WRITE) } == 0 {
        return;
    }
    for offset in (0..len).step_by(DIRECT_ALIGNMENT as usize) {
        unsafe { ptr.add(offset).write(0) };
    }
    if len > 1 {
        unsafe { ptr.add(len - 1).write(0) };
    }
}

#[cfg(not(target_os = "linux"))]
fn populate_arena_pages(ptr: *mut u8, len: usize) {
    for offset in (0..len).step_by(DIRECT_ALIGNMENT as usize) {
        unsafe { ptr.add(offset).write(0) };
    }
    if len > 1 {
        unsafe { ptr.add(len - 1).write(0) };
    }
}

pub trait MemoryRegistrar: Send + Sync {
    fn register(&self, ptr: *mut u8, len: usize) -> Result<()>;
    fn unregister(&self, ptr: *mut u8, len: usize) -> Result<()>;
}

#[derive(Debug)]
pub struct MlockRegistrar;

impl MemoryRegistrar for MlockRegistrar {
    fn register(&self, ptr: *mut u8, len: usize) -> Result<()> {
        #[cfg(unix)]
        {
            if unsafe { libc::mlock(ptr.cast(), len) } != 0 {
                return Err(std::io::Error::last_os_error()).context("mlock boot arena");
            }
            Ok(())
        }
        #[cfg(not(unix))]
        {
            let _ = (ptr, len);
            bail!("OS page locking is unsupported on this platform")
        }
    }

    fn unregister(&self, ptr: *mut u8, len: usize) -> Result<()> {
        #[cfg(unix)]
        {
            if unsafe { libc::munlock(ptr.cast(), len) } != 0 {
                return Err(std::io::Error::last_os_error()).context("munlock boot arena");
            }
            Ok(())
        }
        #[cfg(not(unix))]
        {
            let _ = (ptr, len);
            Ok(())
        }
    }
}

static NEXT_ARENA_ID: AtomicU64 = AtomicU64::new(1);

struct AlignedArena {
    id: u64,
    ptr: NonNull<u8>,
    len: usize,
    layout: Layout,
    registrar: Arc<dyn MemoryRegistrar>,
}

impl fmt::Debug for AlignedArena {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AlignedArena")
            .field("ptr", &self.ptr)
            .field("len", &self.len)
            .field("alignment", &self.layout.align())
            .finish_non_exhaustive()
    }
}

unsafe impl Send for AlignedArena {}
unsafe impl Sync for AlignedArena {}

impl AlignedArena {
    fn new(
        len: usize,
        registrar: Arc<dyn MemoryRegistrar>,
        numa_node: Option<u32>,
    ) -> Result<Self> {
        ensure!(len > 0, "boot arena cannot be empty");
        if let Some(node) = numa_node {
            let _ = set_numa_mempolicy(node);
        }
        let layout = Layout::from_size_align(len, BOOT_ALIGNMENT)?;
        let allocation = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(allocation).context("allocate aligned boot arena")?;
        let _ = advise_hugepage(ptr.as_ptr(), len);
        populate_arena_pages(ptr.as_ptr(), len);
        if let Err(error) = registrar.register(ptr.as_ptr(), len) {
            unsafe { dealloc(ptr.as_ptr(), layout) };
            return Err(error);
        }
        Ok(Self {
            id: NEXT_ARENA_ID.fetch_add(1, Ordering::Relaxed),
            ptr,
            len,
            layout,
            registrar,
        })
    }

    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for AlignedArena {
    fn drop(&mut self) {
        if self
            .registrar
            .unregister(self.ptr.as_ptr(), self.len)
            .is_ok()
        {
            unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
        }
    }
}

#[derive(Debug, Clone)]
pub struct ArenaHandle(Arc<AlignedArena>);

impl ArenaHandle {
    pub fn arena_ptr(&self) -> *mut u8 {
        self.0.ptr.as_ptr()
    }

    pub fn arena_len(&self) -> usize {
        self.0.len
    }

    fn arena_id(&self) -> u64 {
        self.0.id
    }

    fn weak(&self) -> std::sync::Weak<AlignedArena> {
        Arc::downgrade(&self.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum SlotState {
    Empty = 0,
    Filling = 1,
    Ready = 2,
    Dma = 3,
}

impl SlotState {
    fn from_bits(bits: u64) -> Self {
        match bits & STATE_MASK {
            0 => Self::Empty,
            1 => Self::Filling,
            2 => Self::Ready,
            3 => Self::Dma,
            _ => unreachable!("slot state uses only two bits"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReclaimOutcome {
    Reclaimed,
    WrongGeneration,
    WrongState,
}

#[derive(Debug)]
struct BootSlot {
    packed: AtomicU64,
    file_offset: AtomicU64,
    byte_len: AtomicUsize,
}

impl BootSlot {
    fn new() -> Self {
        Self {
            packed: AtomicU64::new(0),
            file_offset: AtomicU64::new(0),
            byte_len: AtomicUsize::new(0),
        }
    }
}

fn validate_generation(generation: u64) -> Result<()> {
    ensure!(
        generation > 0 && generation <= MAX_GENERATION,
        "invalid slot generation"
    );
    Ok(())
}

const fn pack_slot(generation: u64, state: SlotState) -> u64 {
    (generation << 3) | state as u64
}

const fn unpack_generation(packed: u64) -> u64 {
    packed >> 3
}

#[derive(Debug)]
pub struct BootRing {
    arena: Option<Arc<AlignedArena>>,
    slot_bytes: usize,
    slots: Vec<BootSlot>,
    poisoned: AtomicBool,
    poison_message: Mutex<Option<String>>,
}

impl BootRing {
    pub fn new(slot_count: usize, slot_bytes: usize) -> Result<Self> {
        Self::with_registrar(slot_count, slot_bytes, Arc::new(MlockRegistrar))
    }

    pub fn with_registrar(
        slot_count: usize,
        slot_bytes: usize,
        registrar: Arc<dyn MemoryRegistrar>,
    ) -> Result<Self> {
        Self::with_registrar_on_numa(slot_count, slot_bytes, registrar, None)
    }

    pub fn with_registrar_on_numa(
        slot_count: usize,
        slot_bytes: usize,
        registrar: Arc<dyn MemoryRegistrar>,
        numa_node: Option<u32>,
    ) -> Result<Self> {
        ensure!(slot_count > 0, "a boot ring needs at least one slot");
        ensure!(
            slot_bytes >= DIRECT_ALIGNMENT as usize
                && (slot_bytes as u64).is_multiple_of(DIRECT_ALIGNMENT),
            "slot size must be a positive multiple of 4 KiB"
        );
        let arena_bytes = slot_count
            .checked_mul(slot_bytes)
            .context("boot arena size overflow")?;
        let arena = Arc::new(AlignedArena::new(arena_bytes, registrar, numa_node)?);
        let slots = (0..slot_count).map(|_| BootSlot::new()).collect();
        Ok(Self {
            arena: Some(arena),
            slot_bytes,
            slots,
            poisoned: AtomicBool::new(false),
            poison_message: Mutex::new(None),
        })
    }

    pub fn arena_ptr(&self) -> *mut u8 {
        self.arena
            .as_ref()
            .expect("boot arena present")
            .ptr
            .as_ptr()
    }

    pub fn arena_handle(&self) -> ArenaHandle {
        ArenaHandle(Arc::clone(self.arena.as_ref().expect("boot arena present")))
    }

    pub fn prepare_read(
        &mut self,
        index: usize,
        generation: u64,
        file_offset: u64,
        byte_len: usize,
    ) -> Result<ReadRequest> {
        self.begin_fill_at(index, generation, file_offset, byte_len)?;
        let arena = self.arena_handle();
        let buffer = self.slot_mut(index)?;
        let ptr = NonNull::new(buffer.as_mut_ptr()).context("read buffer is null")?;
        Ok(ReadRequest::new(
            ptr,
            file_offset,
            byte_len,
            index,
            generation,
            arena,
        ))
    }

    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    pub fn state(&self, index: usize) -> SlotState {
        SlotState::from_bits(self.slots[index].packed.load(Ordering::Acquire))
    }

    pub fn generation(&self, index: usize) -> u64 {
        unpack_generation(self.slots[index].packed.load(Ordering::Acquire))
    }

    pub fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
    }

    fn ensure_alive(&self) -> Result<()> {
        if !self.is_poisoned() {
            return Ok(());
        }
        let message = self
            .poison_message
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
            .unwrap_or_else(|| "boot ring is poisoned".into());
        bail!(message)
    }

    pub fn poison(&self, message: impl Into<String>) {
        let message = message.into();
        *self
            .poison_message
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(message);
        self.poisoned.store(true, Ordering::Release);
    }

    fn begin_fill_at(
        &self,
        index: usize,
        generation: u64,
        file_offset: u64,
        byte_len: usize,
    ) -> Result<()> {
        self.ensure_alive()?;
        validate_generation(generation)?;
        ensure!(byte_len <= self.slot_bytes, "chunk exceeds boot slot");
        let slot = &self.slots[index];
        let mut current = slot.packed.load(Ordering::Acquire);
        loop {
            let old_generation = unpack_generation(current);
            ensure!(
                SlotState::from_bits(current) == SlotState::Empty,
                "slot {index} is not Empty"
            );
            ensure!(
                generation > old_generation,
                "generation must increase monotonically"
            );
            match slot.packed.compare_exchange_weak(
                current,
                pack_slot(generation, SlotState::Filling),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => current = actual,
            }
        }
        slot.file_offset.store(file_offset, Ordering::Relaxed);
        slot.byte_len.store(byte_len, Ordering::Relaxed);
        Ok(())
    }

    pub fn mark_ready(&self, index: usize, generation: u64) -> Result<()> {
        self.ensure_alive()?;
        validate_generation(generation)?;
        let slot = &self.slots[index];
        slot.packed
            .compare_exchange(
                pack_slot(generation, SlotState::Filling),
                pack_slot(generation, SlotState::Ready),
                Ordering::Release,
                Ordering::Acquire,
            )
            .map_err(|actual| {
                anyhow!(
                    "slot {index} cannot become Ready from generation {} state {:?}",
                    unpack_generation(actual),
                    SlotState::from_bits(actual)
                )
            })?;
        Ok(())
    }

    pub fn begin_dma(&self, index: usize, generation: u64) -> Result<()> {
        self.ensure_alive()?;
        validate_generation(generation)?;
        self.slots[index]
            .packed
            .compare_exchange(
                pack_slot(generation, SlotState::Ready),
                pack_slot(generation, SlotState::Dma),
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .map_err(|actual| {
                anyhow!(
                    "slot {index} cannot start DMA from generation {} state {:?}",
                    unpack_generation(actual),
                    SlotState::from_bits(actual)
                )
            })?;
        Ok(())
    }

    pub fn reclaim_dma(&self, index: usize, generation: u64) -> Result<ReclaimOutcome> {
        self.ensure_alive()?;
        validate_generation(generation)?;
        let slot = &self.slots[index];
        match slot.packed.compare_exchange(
            pack_slot(generation, SlotState::Dma),
            pack_slot(generation, SlotState::Empty),
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => Ok(ReclaimOutcome::Reclaimed),
            Err(actual) if unpack_generation(actual) != generation => {
                Ok(ReclaimOutcome::WrongGeneration)
            }
            Err(_) => Ok(ReclaimOutcome::WrongState),
        }
    }

    pub fn slot(&self, index: usize) -> Result<&[u8]> {
        ensure!(index < self.slots.len(), "slot index out of bounds");
        let start = index * self.slot_bytes;
        Ok(&self.arena.as_ref().expect("boot arena present").as_slice()
            [start..start + self.slot_bytes])
    }

    pub fn slot_mut(&mut self, index: usize) -> Result<&mut [u8]> {
        ensure!(index < self.slots.len(), "slot index out of bounds");
        let state = self.state(index);
        ensure!(
            matches!(state, SlotState::Empty | SlotState::Filling),
            "slot {index} is not writable in {state:?} state"
        );
        let start = index * self.slot_bytes;
        let ptr = self
            .arena
            .as_ref()
            .expect("boot arena present")
            .ptr
            .as_ptr();
        Ok(unsafe { std::slice::from_raw_parts_mut(ptr.add(start), self.slot_bytes) })
    }

    pub fn into_runtime_bounce_pool(mut self) -> RuntimeBouncePool {
        assert!(
            self.slots.iter().all(
                |slot| SlotState::from_bits(slot.packed.load(Ordering::Acquire))
                    == SlotState::Empty
            ),
            "all boot slots must be Empty before runtime reuse"
        );
        RuntimeBouncePool {
            arena: self.arena.take().expect("boot arena present"),
            slot_bytes: self.slot_bytes,
            slot_count: self.slots.len(),
        }
    }
}

#[derive(Debug)]
pub struct RuntimeBouncePool {
    arena: Arc<AlignedArena>,
    slot_bytes: usize,
    slot_count: usize,
}

impl RuntimeBouncePool {
    pub fn arena_ptr(&self) -> *mut u8 {
        self.arena.ptr.as_ptr()
    }

    pub fn slot_mut(&mut self, index: usize) -> Result<&mut [u8]> {
        ensure!(index < self.slot_count, "slot index out of bounds");
        let start = index * self.slot_bytes;
        let ptr = self.arena.ptr.as_ptr();
        Ok(unsafe { std::slice::from_raw_parts_mut(ptr.add(start), self.slot_bytes) })
    }
}

pub struct ReadRequest {
    ptr: NonNull<u8>,
    offset: u64,
    len: usize,
    slot: usize,
    generation: u64,
    arena: ArenaHandle,
}

unsafe impl Send for ReadRequest {}

impl ReadRequest {
    fn new(
        ptr: NonNull<u8>,
        offset: u64,
        len: usize,
        slot: usize,
        generation: u64,
        arena: ArenaHandle,
    ) -> Self {
        Self {
            ptr,
            offset,
            len,
            slot,
            generation,
            arena,
        }
    }

    pub fn arena(&self) -> &ArenaHandle {
        &self.arena
    }

    pub fn slot(&self) -> usize {
        self.slot
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn offset(&self) -> u64 {
        self.offset
    }

    pub fn buffer(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

pub struct ReadCompletion {
    request: ReadRequest,
    result: Result<usize>,
}

impl ReadCompletion {
    pub fn new(request: ReadRequest, result: Result<usize>) -> Self {
        Self { request, result }
    }

    pub fn into_parts(self) -> (ReadRequest, Result<usize>) {
        (self.request, self.result)
    }
}

pub trait ReadBackend: Send + Sync {
    fn read_at(&self, offset: u64, buffer: &mut [u8]) -> Result<usize>;
    fn source_path(&self) -> &Path;

    fn read_request(&self, request: &mut ReadRequest) -> Result<usize> {
        self.read_at(request.offset, request.buffer())
    }

    fn max_readers(&self) -> usize {
        8
    }

    fn advise_ahead(&self, _offset: u64, _len: usize) {}

    fn advise_done(&self, _offset: u64, _len: usize) {}

    fn filesystem_kind(&self) -> FilesystemKind {
        classify_filesystem(self.source_path()).unwrap_or(FilesystemKind::Other(0))
    }

    fn read_many(&self, requests: Vec<ReadRequest>) -> Result<Vec<ReadCompletion>> {
        let total = requests.len();
        if total == 0 {
            return Ok(Vec::new());
        }
        let workers = total.min(self.max_readers().max(1));
        let requests = Mutex::new(requests.into_iter());
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            for _ in 0..workers {
                let sender = sender.clone();
                let requests = &requests;
                scope.spawn(move || {
                    loop {
                        let request = requests
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner())
                            .next();
                        let Some(mut request) = request else {
                            break;
                        };
                        let result = self.read_request(&mut request);
                        if sender.send(ReadCompletion::new(request, result)).is_err() {
                            break;
                        }
                    }
                });
            }
            drop(sender);
            let mut completions = Vec::with_capacity(total);
            for _ in 0..total {
                match receiver.recv() {
                    Ok(completion) => completions.push(completion),
                    Err(error) => {
                        return Err(anyhow!(error).context("read workers stopped"));
                    }
                }
            }
            Ok(completions)
        })
    }

    fn stats(&self) -> ReadBackendStats {
        ReadBackendStats::default()
    }

    fn temperature(&self) -> BootTemperature {
        BootTemperature::Cold
    }
}

#[cfg(unix)]
fn read_full(file: &File, offset: u64, buffer: &mut [u8]) -> std::io::Result<usize> {
    use std::os::unix::fs::FileExt;

    let mut completed = 0usize;
    while completed < buffer.len() {
        let count = file.read_at(&mut buffer[completed..], offset + completed as u64)?;
        if count == 0 {
            break;
        }
        completed += count;
    }
    Ok(completed)
}

#[cfg(not(unix))]
fn read_full(_file: &File, _offset: u64, _buffer: &mut [u8]) -> std::io::Result<usize> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "positional reads are unsupported on this platform",
    ))
}

fn open_buffered_files(path: &Path, readers: usize) -> Result<Vec<File>> {
    (0..readers)
        .map(|_| File::open(path).with_context(|| format!("open {}", path.display())))
        .collect()
}

#[cfg(target_os = "linux")]
fn open_direct_files(path: &Path, readers: usize) -> Result<Vec<File>> {
    use std::fs::OpenOptions;
    use std::os::unix::fs::OpenOptionsExt;

    (0..readers)
        .map(|_| {
            OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_DIRECT)
                .open(path)
                .with_context(|| format!("open {} with O_DIRECT", path.display()))
        })
        .collect()
}

fn clone_files(files: &[File]) -> Result<Vec<File>> {
    files
        .iter()
        .map(File::try_clone)
        .collect::<Result<Vec<_>, _>>()
        .map_err(Into::into)
}

fn fallbackable(error: &std::io::Error) -> bool {
    matches!(
        error.raw_os_error(),
        Some(code) if code == libc::EINVAL || code == libc::EOPNOTSUPP || code == libc::ENOTSUP
    )
}

fn fallbackable_context(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        cause
            .downcast_ref::<std::io::Error>()
            .is_some_and(fallbackable)
    })
}

pub struct PreadDirect {
    path: PathBuf,
    files: Vec<File>,
    buffered_files: Vec<File>,
    direct: bool,
    temperature: BootTemperature,
    fs_kind: FilesystemKind,
    next: AtomicUsize,
    direct_bytes: AtomicU64,
    buffered_bytes: AtomicU64,
    buffered_fallbacks: AtomicU64,
}

impl PreadDirect {
    pub fn open(path: impl AsRef<Path>, readers: usize) -> Result<Self> {
        ensure!(readers > 0, "reader count must be nonzero");
        let path = path.as_ref();
        #[cfg(target_os = "linux")]
        {
            Self::open_with_openers(path, readers, open_direct_files, open_buffered_files)
        }
        #[cfg(not(target_os = "linux"))]
        Self::buffered(path, readers)
    }

    pub fn open_with_openers(
        path: impl AsRef<Path>,
        readers: usize,
        direct_opener: impl FnOnce(&Path, usize) -> Result<Vec<File>>,
        buffered_opener: impl FnOnce(&Path, usize) -> Result<Vec<File>>,
    ) -> Result<Self> {
        ensure!(readers > 0, "reader count must be nonzero");
        let path = path.as_ref();
        match direct_opener(path, readers) {
            Ok(files) => {
                let buffered_files = buffered_opener(path, readers)?;
                Ok(Self::new(path, files, buffered_files, true))
            }
            Err(error) if fallbackable_context(&error) => {
                let buffered_files = buffered_opener(path, readers)?;
                let files = clone_files(&buffered_files)?;
                Ok(Self::new(path, files, buffered_files, false))
            }
            Err(error) => Err(error),
        }
    }

    pub fn resident(path: impl AsRef<Path>, readers: usize) -> Result<Self> {
        let mut backend = Self::buffered(path, readers)?;
        ensure!(
            backend.files[0].metadata()?.len() > 0,
            "empty resident image"
        );
        backend.temperature = BootTemperature::Warm;
        Ok(backend)
    }

    pub fn buffered(path: impl AsRef<Path>, readers: usize) -> Result<Self> {
        ensure!(readers > 0, "reader count must be nonzero");
        let path = path.as_ref();
        let buffered_files = open_buffered_files(path, readers)?;
        let files = clone_files(&buffered_files)?;
        Ok(Self::new(path, files, buffered_files, false))
    }

    fn new(path: &Path, files: Vec<File>, buffered_files: Vec<File>, direct: bool) -> Self {
        let fs_kind = classify_filesystem(path).unwrap_or(FilesystemKind::Other(0));
        if !direct && !fs_kind.is_warm_zero_copy() {
            for file in &buffered_files {
                fadvise_sequential(file);
            }
        }
        Self {
            path: path.to_path_buf(),
            files,
            buffered_files,
            direct,
            temperature: BootTemperature::Cold,
            fs_kind,
            next: AtomicUsize::new(0),
            direct_bytes: AtomicU64::new(0),
            buffered_bytes: AtomicU64::new(0),
            buffered_fallbacks: AtomicU64::new(0),
        }
    }

    fn next_file(&self) -> &File {
        let index = self.next.fetch_add(1, Ordering::Relaxed) % self.files.len();
        &self.files[index]
    }

    fn next_buffered_file(&self) -> &File {
        let index = self.next.fetch_add(1, Ordering::Relaxed) % self.buffered_files.len();
        &self.buffered_files[index]
    }

    fn record_success(&self, count: usize, direct: bool) {
        let count = count as u64;
        if direct {
            self.direct_bytes.fetch_add(count, Ordering::Relaxed);
        } else {
            self.buffered_bytes.fetch_add(count, Ordering::Relaxed);
        }
    }

    fn buffered_read(&self, offset: u64, buffer: &mut [u8]) -> Result<usize> {
        let count = read_full(self.next_buffered_file(), offset, buffer)?;
        self.record_success(count, false);
        Ok(count)
    }
}

impl ReadBackend for PreadDirect {
    fn read_at(&self, offset: u64, buffer: &mut [u8]) -> Result<usize> {
        if buffer.is_empty() {
            return Ok(0);
        }
        let aligned = offset.is_multiple_of(DIRECT_ALIGNMENT)
            && (buffer.len() as u64).is_multiple_of(DIRECT_ALIGNMENT)
            && (buffer.as_ptr() as usize).is_multiple_of(DIRECT_ALIGNMENT as usize);
        if self.direct && aligned {
            match read_full(self.next_file(), offset, buffer) {
                Ok(count) => {
                    self.record_success(count, true);
                    return Ok(count);
                }
                Err(error) if fallbackable(&error) => {
                    self.buffered_fallbacks.fetch_add(1, Ordering::Relaxed);
                }
                Err(error) => return Err(error.into()),
            }
        } else if self.direct {
            self.buffered_fallbacks.fetch_add(1, Ordering::Relaxed);
        }
        self.buffered_read(offset, buffer)
    }

    fn source_path(&self) -> &Path {
        &self.path
    }

    fn temperature(&self) -> BootTemperature {
        self.temperature
    }

    fn max_readers(&self) -> usize {
        self.files.len()
    }

    fn filesystem_kind(&self) -> FilesystemKind {
        self.fs_kind
    }

    fn advise_ahead(&self, offset: u64, len: usize) {
        if self.direct
            || self.temperature == BootTemperature::Warm
            || self.fs_kind.is_warm_zero_copy()
        {
            return;
        }
        if let Some(file) = self.buffered_files.first() {
            fadvise_willneed(file, offset, len as u64);
        }
    }

    fn advise_done(&self, offset: u64, len: usize) {
        if self.direct
            || self.temperature == BootTemperature::Warm
            || self.fs_kind.is_warm_zero_copy()
        {
            return;
        }
        if let Some(file) = self.buffered_files.first() {
            fadvise_dontneed(file, offset, len as u64);
        }
    }

    fn stats(&self) -> ReadBackendStats {
        let direct_bytes = self.direct_bytes.load(Ordering::Relaxed);
        let buffered_bytes = self.buffered_bytes.load(Ordering::Relaxed);
        ReadBackendStats {
            bytes_read: direct_bytes + buffered_bytes,
            direct_bytes,
            buffered_bytes,
            buffered_fallbacks: self.buffered_fallbacks.load(Ordering::Relaxed),
        }
    }
}

pub struct IoUring {
    fallback: PreadDirect,
    raw: Option<Vec<Mutex<raw::RawIoUring>>>,
    next_ring: AtomicUsize,
}

impl IoUring {
    pub fn open(path: impl AsRef<Path>, readers: usize, queue_depth: usize) -> Result<Self> {
        ensure!(
            queue_depth > 0 && queue_depth <= 64,
            "io_uring queue count must be between 1 and 64"
        );
        #[cfg(all(target_os = "linux", feature = "io-uring"))]
        {
            let ring_entries = queue_depth.max(DEFAULT_IO_URING_DEPTH);
            match Self::open_with_ring_opener(path.as_ref(), readers, queue_depth, |_| {
                raw::RawIoUring::new(ring_entries)
            }) {
                Ok(ring) => Ok(ring),
                Err(error) if is_seccomp_unavailable(&error) => Ok(Self {
                    fallback: PreadDirect::open(path, readers)?,
                    raw: None,
                    next_ring: AtomicUsize::new(0),
                }),
                Err(error) => Err(error),
            }
        }
        #[cfg(not(all(target_os = "linux", feature = "io-uring")))]
        {
            let _ = queue_depth;
            Ok(Self {
                fallback: PreadDirect::open(path, readers)?,
                raw: None,
                next_ring: AtomicUsize::new(0),
            })
        }
    }

    pub fn open_with_ring_opener(
        path: impl AsRef<Path>,
        readers: usize,
        queue_depth: usize,
        mut opener: impl FnMut(usize) -> std::io::Result<raw::RawIoUring>,
    ) -> Result<Self> {
        ensure!(
            queue_depth > 0 && queue_depth <= 64,
            "io_uring queue count must be between 1 and 64"
        );
        let fallback = PreadDirect::open(path, readers)?;
        let mut rings = Vec::with_capacity(queue_depth);
        for index in 0..queue_depth {
            let ring = opener(1).with_context(|| format!("create io_uring ring {index}"))?;
            rings.push(Mutex::new(ring));
        }
        Self::with_raw_rings(fallback, rings)
    }

    pub fn with_raw_rings(
        fallback: PreadDirect,
        rings: Vec<Mutex<raw::RawIoUring>>,
    ) -> Result<Self> {
        ensure!(!rings.is_empty(), "io_uring needs at least one ring");
        Ok(Self {
            fallback,
            raw: Some(rings),
            next_ring: AtomicUsize::new(0),
        })
    }

    fn has_quarantined_ring(&self) -> Result<bool> {
        let Some(rings) = &self.raw else {
            return Ok(false);
        };
        for ring in rings {
            if ring
                .lock()
                .map_err(|_| anyhow!("io_uring submission lock poisoned"))?
                .is_quarantined()
            {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

#[cfg(all(target_os = "linux", feature = "io-uring"))]
fn is_seccomp_unavailable(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        cause.downcast_ref::<std::io::Error>().is_some_and(|io| {
            matches!(io.raw_os_error(), Some(code) if code == libc::EPERM || code == libc::ENOSYS)
        })
    })
}

impl ReadBackend for IoUring {
    fn read_at(&self, offset: u64, buffer: &mut [u8]) -> Result<usize> {
        ensure!(!self.has_quarantined_ring()?, "io_uring is quarantined");
        self.fallback.read_at(offset, buffer)
    }

    fn read_request(&self, request: &mut ReadRequest) -> Result<usize> {
        if self.raw.is_none() {
            return self.fallback.read_request(request);
        }
        ensure!(!self.has_quarantined_ring()?, "io_uring is quarantined");
        let aligned = request.offset.is_multiple_of(DIRECT_ALIGNMENT)
            && (request.len as u64).is_multiple_of(DIRECT_ALIGNMENT)
            && (request.ptr.as_ptr() as usize).is_multiple_of(DIRECT_ALIGNMENT as usize);
        if !aligned {
            return self.fallback.read_request(request);
        }
        let rings = self.raw.as_ref().expect("raw rings present");
        let index = self.next_ring.fetch_add(1, Ordering::Relaxed) % rings.len();
        let file = self.fallback.next_file();
        let result = rings[index]
            .lock()
            .map_err(|_| anyhow!("io_uring submission lock poisoned"))?
            .read_request(file, request);
        match result {
            Ok(count) => {
                self.fallback.record_success(count, self.fallback.direct);
                Ok(count)
            }
            Err(error) if !error.is_quarantined() && fallbackable(error.as_io_error()) => {
                self.fallback
                    .buffered_fallbacks
                    .fetch_add(1, Ordering::Relaxed);
                self.fallback
                    .buffered_read(request.offset, request.buffer())
            }
            Err(error) => Err(anyhow::Error::new(error).context("io_uring read failed")),
        }
    }

    fn source_path(&self) -> &Path {
        self.fallback.source_path()
    }

    fn max_readers(&self) -> usize {
        self.raw.as_ref().map_or(1, |rings| rings.len())
    }

    fn stats(&self) -> ReadBackendStats {
        self.fallback.stats()
    }

    fn advise_ahead(&self, offset: u64, len: usize) {
        self.fallback.advise_ahead(offset, len);
    }

    fn advise_done(&self, offset: u64, len: usize) {
        self.fallback.advise_done(offset, len);
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WarmBootReport {
    pub sampled_pages: usize,
    pub resident_pages: usize,
    pub threshold: f64,
}

impl WarmBootReport {
    pub fn is_warm(&self) -> bool {
        self.sampled_pages > 0
            && self.resident_pages as f64 / self.sampled_pages as f64 >= self.threshold
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct GdsStats {
    pub direct: u64,
    pub posix_fallback: u64,
    pub unaligned: u64,
    pub sparse: u64,
    pub staged: u64,
}

impl GdsStats {
    pub fn record_attempt(&mut self, aligned: bool, sparse: bool) {
        if !aligned {
            self.unaligned = self.unaligned.saturating_add(1);
        }
        if sparse {
            self.sparse = self.sparse.saturating_add(1);
        }
    }

    pub fn record_completion(
        &mut self,
        requested: usize,
        completion: &GdsReadCompletion,
        posix_fallback: bool,
    ) {
        if completion.byte_len != requested {
            return;
        }
        match completion.kind {
            GdsReadKind::Direct => self.direct = self.direct.saturating_add(1),
            GdsReadKind::Staged => {
                self.staged = self.staged.saturating_add(1);
                if posix_fallback {
                    self.posix_fallback = self.posix_fallback.saturating_add(1);
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GdsReadKind {
    Direct,
    Staged,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdsReadCompletion {
    pub byte_len: usize,
    pub kind: GdsReadKind,
}

impl GdsReadCompletion {
    pub fn new(byte_len: usize, kind: GdsReadKind) -> Self {
        Self { byte_len, kind }
    }
}

pub trait GdsCuFile: Send + Sync {
    fn read_to_device(
        &self,
        file: &File,
        offset: u64,
        device_ptr: *mut u8,
        byte_len: usize,
    ) -> Result<GdsReadCompletion>;

    fn stats(&self) -> GdsStats;
}

#[derive(Debug, Clone)]
pub struct BootOptions {
    pub slot_count: usize,
    pub chunk_bytes: usize,
    pub expected_file_sha256: Option<String>,
    pub verify_payload_sha256: bool,
}

impl Default for BootOptions {
    fn default() -> Self {
        Self {
            slot_count: 32,
            chunk_bytes: 16 * 1024 * 1024,
            expected_file_sha256: None,
            verify_payload_sha256: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DmaRequest<'a> {
    pub stream: usize,
    pub source: &'a [u8],
    pub device_offset: u64,
    pub group: TensorGroup,
    pub arena: ArenaHandle,
}

#[derive(Debug, Clone)]
pub struct DmaEvent {
    pub id: u64,
    pub stream: usize,
    pub device_offset: u64,
    pub byte_len: usize,
    pub group: TensorGroup,
    arena: ArenaHandle,
}

impl DmaEvent {
    pub fn new(
        id: u64,
        stream: usize,
        device_offset: u64,
        byte_len: usize,
        group: TensorGroup,
        arena: &ArenaHandle,
    ) -> Self {
        Self {
            id,
            stream,
            device_offset,
            byte_len,
            group,
            arena: arena.clone(),
        }
    }

    pub fn arena(&self) -> &ArenaHandle {
        &self.arena
    }
}

pub trait DmaSink: Send + Sync {
    fn copy_async(&self, request: DmaRequest<'_>) -> Result<DmaEvent>;
    fn record_event(&self, event: &DmaEvent) -> Result<()>;
    fn sync_event(&self, event: &DmaEvent) -> Result<()>;
    fn defer_event(&self, event: &DmaEvent) -> Result<()>;

    fn activate(&self) -> Result<()> {
        Ok(())
    }

    fn device_ptr(&self) -> *mut u8 {
        std::ptr::null_mut()
    }

    fn byte_len(&self) -> usize {
        0
    }
}

#[derive(Debug)]
pub struct ProgressiveBoot {
    pub report: BootTimingReport,
    pub ready_states: Vec<ProgressiveReadyState>,
    pub bounce_pool: RuntimeBouncePool,
}

#[derive(Debug, Clone, Copy)]
pub struct ChunkPlan {
    pub file_offset: u64,
    pub byte_len: usize,
}

#[derive(Debug, Clone)]
struct PendingDma {
    slot: usize,
    generation: u64,
    event: DmaEvent,
}

enum BackendHandle<'a> {
    Borrowed(&'a dyn ReadBackend),
    Shared(Arc<dyn ReadBackend>),
}

impl<'a> std::ops::Deref for BackendHandle<'a> {
    type Target = dyn ReadBackend + 'a;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Borrowed(backend) => *backend,
            Self::Shared(backend) => backend.as_ref(),
        }
    }
}

enum SinkHandle<'a> {
    Borrowed(&'a dyn DmaSink),
    Shared(Arc<dyn DmaSink>),
}

impl<'a> std::ops::Deref for SinkHandle<'a> {
    type Target = dyn DmaSink + 'a;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Borrowed(sink) => *sink,
            Self::Shared(sink) => sink.as_ref(),
        }
    }
}

struct BootRunner<'a> {
    ring: BootRing,
    backend: BackendHandle<'a>,
    sink: SinkHandle<'a>,
    report: BootTimingReport,
    pending: Vec<PendingDma>,
    next_slot: usize,
    next_stream: usize,
}

impl<'a> BootRunner<'a> {
    fn with_handles(
        ring: BootRing,
        backend: BackendHandle<'a>,
        sink: SinkHandle<'a>,
        report: BootTimingReport,
    ) -> Self {
        Self {
            ring,
            backend,
            sink,
            report,
            pending: Vec::new(),
            next_slot: 0,
            next_stream: 0,
        }
    }

    fn fail_ref(&mut self, error: anyhow::Error) -> anyhow::Error {
        self.ring.poison(format!("{error:#}"));
        let mut messages = vec![format!("{error:#}")];
        for pending in self.pending.drain(..).rev() {
            if let Err(cleanup) = self.sink.defer_event(&pending.event) {
                messages.push(format!("deferred DMA cleanup failed: {cleanup:#}"));
                std::mem::forget(pending.event);
            }
        }
        anyhow!(messages.join("; "))
    }

    fn run_group(
        &mut self,
        manifest: &NcbinManifest,
        group: TensorGroup,
        chunk_bytes: usize,
    ) -> Result<()> {
        let chunks = plan_group_chunks(manifest, group, chunk_bytes)?;
        if chunks.is_empty() {
            return self.drain();
        }
        let BootRunner {
            ring,
            backend,
            sink,
            report,
            pending,
            next_slot,
            next_stream,
        } = self;
        let workers = backend
            .max_readers()
            .max(1)
            .min(ring.slot_count())
            .min(chunks.len());
        let mut queue: VecDeque<ChunkPlan> = chunks.into_iter().collect();
        let mut metadata: Vec<Option<ChunkPlan>> = std::iter::repeat_with(|| None)
            .take(ring.slot_count())
            .collect();
        let (job_tx, job_rx) = std::sync::mpsc::channel::<ReadRequest>();
        let job_rx = Mutex::new(job_rx);
        let (done_tx, done_rx) = std::sync::mpsc::channel::<ReadCompletion>();
        let shared_backend: &BackendHandle<'a> = backend;
        let group_wall_started = Instant::now();
        let mut first_dma_issued: Option<Instant> = None;
        let result = std::thread::scope(|scope| -> Result<()> {
            for _ in 0..workers {
                let job_rx = &job_rx;
                let done_tx = done_tx.clone();
                scope.spawn(move || {
                    loop {
                        let request = job_rx
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner())
                            .recv();
                        let Ok(mut request) = request else {
                            break;
                        };
                        let outcome = shared_backend.read_request(&mut request);
                        if done_tx.send(ReadCompletion::new(request, outcome)).is_err() {
                            break;
                        }
                    }
                });
            }
            drop(done_tx);

            let mut in_flight = 0usize;
            let dma_reserve = if ring.slot_count() >= 8 {
                (ring.slot_count() / 4).max(2)
            } else {
                0
            };
            let max_in_flight = ring.slot_count() - dma_reserve;
            let advise_window = workers.clamp(1, 4);
            let mut advised_end = 0u64;
            let mut job_tx = Some(job_tx);
            loop {
                while in_flight < max_in_flight {
                    let Some(chunk) = queue.pop_front() else {
                        break;
                    };
                    let mut next_offset = advised_end;
                    for upcoming in queue.iter().take(advise_window) {
                        let end = upcoming
                            .file_offset
                            .saturating_add(upcoming.byte_len as u64);
                        if end > next_offset {
                            shared_backend.advise_ahead(upcoming.file_offset, upcoming.byte_len);
                            next_offset = end;
                        }
                    }
                    advised_end = next_offset;
                    let slot = acquire_slot_fields(ring, sink, report, pending, next_slot)?;
                    let generation = ring
                        .generation(slot)
                        .checked_add(1)
                        .context("slot generation overflow")?;
                    let request = ring
                        .prepare_read(slot, generation, chunk.file_offset, chunk.byte_len)
                        .map_err(|error| poison_ring(ring, error))?;
                    metadata[request.slot] = Some(chunk);
                    let Some(sender) = &job_tx else {
                        return Err(poison_ring(
                            ring,
                            anyhow!("boot read dispatch closed early"),
                        ));
                    };
                    if sender.send(request).is_err() {
                        return Err(poison_ring(ring, anyhow!("boot read workers stopped")));
                    }
                    in_flight += 1;
                }
                if queue.is_empty() {
                    job_tx.take();
                }
                if in_flight == 0 {
                    break;
                }
                let mut next_completion = Some(done_rx.recv().map_err(|error| {
                    poison_ring(ring, anyhow!(error).context("boot read workers stopped"))
                })?);
                while let Some(completion) = next_completion {
                    in_flight -= 1;
                    let (request, outcome) = completion.into_parts();
                    let slot = request.slot();
                    let chunk = metadata[slot]
                        .take()
                        .context("read completion has no prepared chunk")?;
                    let count = match outcome {
                        Ok(count) => count,
                        Err(error) => {
                            return Err(poison_ring(ring, error.context("boot read failed")));
                        }
                    };
                    complete_chunk_fields(
                        ChunkDispatch {
                            ring,
                            sink,
                            report,
                            pending,
                            next_stream,
                            first_dma_issued: &mut first_dma_issued,
                        },
                        group,
                        chunk,
                        &request,
                        count,
                        manifest.payload_offset,
                    )?;
                    shared_backend.advise_done(chunk.file_offset, chunk.byte_len);
                    next_completion = done_rx.try_recv().ok();
                }
            }
            job_tx.take();
            Ok(())
        });
        result?;
        self.drain()?;
        if group == TensorGroup::Core {
            self.report.core_read_ms += group_wall_started.elapsed().as_secs_f64() * 1_000.0;
            if let Some(issued) = first_dma_issued {
                self.report.core_h2d_ms += issued.elapsed().as_secs_f64() * 1_000.0;
            }
        }
        Ok(())
    }

    fn drain(&mut self) -> Result<()> {
        while let Some(item) = self.pending.last().cloned() {
            sync_pending_fields(&self.ring, &self.sink, &mut self.report, item)?;
            self.pending.pop();
        }
        Ok(())
    }
}

fn poison_ring(ring: &BootRing, error: anyhow::Error) -> anyhow::Error {
    ring.poison(format!("{error:#}"));
    error
}

fn acquire_slot_fields(
    ring: &BootRing,
    sink: &SinkHandle<'_>,
    report: &mut BootTimingReport,
    pending: &mut Vec<PendingDma>,
    next_slot: &mut usize,
) -> Result<usize> {
    for _ in 0..ring.slot_count() {
        let index = *next_slot;
        *next_slot = (index + 1) % ring.slot_count();
        if ring.state(index) == SlotState::Empty {
            return Ok(index);
        }
    }
    let oldest = pending
        .first()
        .cloned()
        .context("ring has no free slot or DMA")?;
    let slot = oldest.slot;
    sync_pending_fields(ring, sink, report, oldest)?;
    pending.remove(0);
    Ok(slot)
}

fn sync_pending_fields(
    ring: &BootRing,
    sink: &SinkHandle<'_>,
    report: &mut BootTimingReport,
    item: PendingDma,
) -> Result<()> {
    if let Err(error) = sink.sync_event(&item.event) {
        return Err(poison_ring(
            ring,
            error.context("CUDA event synchronization failed"),
        ));
    }
    let reclaimed = ring
        .reclaim_dma(item.slot, item.generation)
        .map_err(|error| poison_ring(ring, error))?;
    if reclaimed != ReclaimOutcome::Reclaimed {
        return Err(poison_ring(
            ring,
            anyhow!("completed DMA slot changed ownership before reclamation"),
        ));
    }
    report.bytes_h2d = report
        .bytes_h2d
        .checked_add(item.event.byte_len as u64)
        .context("H2D byte counter overflow")?;
    Ok(())
}

struct ChunkDispatch<'a, 'b> {
    ring: &'a BootRing,
    sink: &'a SinkHandle<'b>,
    report: &'a mut BootTimingReport,
    pending: &'a mut Vec<PendingDma>,
    next_stream: &'a mut usize,
    first_dma_issued: &'a mut Option<Instant>,
}

fn complete_chunk_fields(
    dispatch: ChunkDispatch<'_, '_>,
    group: TensorGroup,
    chunk: ChunkPlan,
    request: &ReadRequest,
    count: usize,
    payload_offset: u64,
) -> Result<()> {
    let ChunkDispatch {
        ring,
        sink,
        report,
        pending,
        next_stream,
        first_dma_issued,
    } = dispatch;
    let slot = request.slot();
    let generation = request.generation();
    if count != chunk.byte_len {
        return Err(poison_ring(
            ring,
            anyhow!(
                "short read at offset {}: expected {} bytes, got {count}",
                chunk.file_offset,
                chunk.byte_len
            ),
        ));
    }
    report.bytes_read_disk = report
        .bytes_read_disk
        .checked_add(count as u64)
        .context("disk byte counter overflow")?;
    ring.mark_ready(slot, generation)
        .and_then(|()| ring.begin_dma(slot, generation))
        .map_err(|error| poison_ring(ring, error))?;

    let published_offset = ring.slots[slot].file_offset.load(Ordering::Acquire);
    let published_len = ring.slots[slot].byte_len.load(Ordering::Acquire);
    let device_offset = match published_offset.checked_sub(payload_offset) {
        Some(offset) => offset,
        None => {
            return Err(poison_ring(
                ring,
                anyhow!("slot metadata precedes the payload"),
            ));
        }
    };
    let stream = *next_stream;
    let issued = Instant::now();
    if first_dma_issued.is_none() {
        *first_dma_issued = Some(issued);
    }
    let event = {
        let source = &ring.slot(slot).map_err(|error| poison_ring(ring, error))?[..published_len];
        sink.copy_async(DmaRequest {
            stream,
            source,
            device_offset,
            group,
            arena: ring.arena_handle(),
        })
    };
    let event = match event {
        Ok(event) => event,
        Err(error) => {
            let event = DmaEvent::new(
                0,
                stream,
                device_offset,
                published_len,
                group,
                &ring.arena_handle(),
            );
            pending.push(PendingDma {
                slot,
                generation,
                event,
            });
            return Err(poison_ring(ring, error.context("CUDA H2D copy failed")));
        }
    };
    pending.push(PendingDma {
        slot,
        generation,
        event,
    });
    let valid = {
        let event = &pending.last().expect("pending DMA present").event;
        event.byte_len == published_len
            && event.group == group
            && event.stream == stream
            && event.device_offset == device_offset
    };
    if !valid {
        return Err(poison_ring(
            ring,
            anyhow!("DMA event metadata does not match the boot chunk"),
        ));
    }
    let event = &pending.last().expect("pending DMA present").event;
    if let Err(error) = sink.record_event(event) {
        return Err(poison_ring(ring, error.context("CUDA event record failed")));
    }
    *next_stream = (stream + 1) % 2;
    Ok(())
}

pub fn plan_group_chunks(
    manifest: &NcbinManifest,
    group: TensorGroup,
    chunk_bytes: usize,
) -> Result<Vec<ChunkPlan>> {
    let mut intervals = Vec::new();
    for entry in manifest
        .entries
        .iter()
        .filter(|entry| entry.tensor_group == group)
    {
        intervals.push((entry.offset, entry.offset + entry.byte_len));
        if let (Some(offset), Some(byte_len)) = (entry.scale_offset, entry.scale_byte_len) {
            intervals.push((offset, offset + byte_len));
        }
    }
    intervals.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (start, end) in intervals {
        if let Some(last) = merged.last_mut()
            && start <= last.1.saturating_add(256)
        {
            last.1 = last.1.max(end);
        } else {
            merged.push((start, end));
        }
    }

    let mut chunks = Vec::new();
    for (mut start, end) in merged {
        while start < end {
            let remainder = start % DIRECT_ALIGNMENT;
            let head = if remainder == 0 {
                0
            } else {
                DIRECT_ALIGNMENT - remainder
            };
            let remaining = end - start;
            let byte_len = if head > 0 {
                remaining.min(head)
            } else {
                remaining.min(chunk_bytes as u64)
            };
            chunks.push(ChunkPlan {
                file_offset: start,
                byte_len: usize::try_from(byte_len)?,
            });
            start += byte_len;
        }
    }
    Ok(chunks)
}

pub struct ProgressiveSession<'a> {
    runner: BootRunner<'a>,
    manifest: NcbinManifest,
    chunk_bytes: usize,
    started: Instant,
    completed: [bool; 3],
    ready_states: Vec<ProgressiveReadyState>,
    startup_report: bool,
}

impl<'a> ProgressiveSession<'a> {
    pub fn new(
        path: impl AsRef<Path>,
        backend: &'a dyn ReadBackend,
        sink: &'a dyn DmaSink,
        registrar: Arc<dyn MemoryRegistrar>,
        options: BootOptions,
    ) -> Result<Self> {
        Self::new_on_numa(path, backend, sink, registrar, options, None)
    }

    pub fn new_on_numa(
        path: impl AsRef<Path>,
        backend: &'a dyn ReadBackend,
        sink: &'a dyn DmaSink,
        registrar: Arc<dyn MemoryRegistrar>,
        options: BootOptions,
        numa_node: Option<u32>,
    ) -> Result<Self> {
        Self::with_handles(
            path.as_ref(),
            BackendHandle::Borrowed(backend),
            SinkHandle::Borrowed(sink),
            registrar,
            options,
            numa_node,
        )
    }

    fn with_handles(
        path: &Path,
        backend: BackendHandle<'a>,
        sink: SinkHandle<'a>,
        registrar: Arc<dyn MemoryRegistrar>,
        options: BootOptions,
        numa_node: Option<u32>,
    ) -> Result<Self> {
        ensure!(options.slot_count >= 2, "progressive boot needs two slots");
        ensure!(
            options.chunk_bytes >= DIRECT_ALIGNMENT as usize
                && (options.chunk_bytes as u64).is_multiple_of(DIRECT_ALIGNMENT),
            "chunk size must be a multiple of 4 KiB"
        );
        ensure!(
            backend.source_path() == path,
            "read backend source {} does not match boot image {}",
            backend.source_path().display(),
            path.display()
        );
        let started = Instant::now();
        let manifest_started = Instant::now();
        let header = ncbin::parse_header(path)?;
        if options.verify_payload_sha256 {
            ncbin::verify_file(path).context("payload SHA-256 verification failed")?;
        }
        if let Some(expected) = options.expected_file_sha256.as_deref() {
            let actual = ncbin::sha256_file(path)?;
            ensure!(actual == expected, "full-file SHA-256 mismatch");
        }
        let report = BootTimingReport {
            manifest_ms: manifest_started.elapsed().as_secs_f64() * 1_000.0,
            cold_or_warm: backend.temperature(),
            ..BootTimingReport::default()
        };
        let allocation_started = Instant::now();
        let ring = BootRing::with_registrar_on_numa(
            options.slot_count,
            options.chunk_bytes,
            registrar,
            numa_node,
        )?;
        let mut report = report;
        report.alloc_ms = allocation_started.elapsed().as_secs_f64() * 1_000.0;
        Ok(Self {
            runner: BootRunner::with_handles(ring, backend, sink, report),
            manifest: header.manifest,
            chunk_bytes: options.chunk_bytes,
            started,
            completed: [false; 3],
            ready_states: Vec::with_capacity(3),
            startup_report: true,
        })
    }

    pub fn load_group(
        &mut self,
        group: TensorGroup,
        on_ready: impl FnOnce(ProgressiveReadyState),
    ) -> Result<BootTimingReport> {
        let group_index = match group {
            TensorGroup::Core => 0,
            TensorGroup::Mtp => 1,
            TensorGroup::Vision => 2,
        };
        ensure!(
            !self.completed[group_index],
            "boot group was already loaded"
        );
        let group_started = Instant::now();
        let io_before = self.runner.backend.stats();
        let bytes_read_before = self.runner.report.bytes_read_disk;
        let bytes_h2d_before = self.runner.report.bytes_h2d;
        let core_read_before = self.runner.report.core_read_ms;
        let core_h2d_before = self.runner.report.core_h2d_ms;
        if let Err(error) = self
            .runner
            .run_group(&self.manifest, group, self.chunk_bytes)
        {
            return Err(self.runner.fail_ref(error));
        }
        let elapsed = group_started.elapsed().as_secs_f64() * 1_000.0;
        let io = self.runner.backend.stats().delta(io_before);
        self.runner.report.io += io;
        let cumulative = self.started.elapsed().as_secs_f64() * 1_000.0;
        let ready = match group {
            TensorGroup::Core => {
                self.runner.report.text_ready_ms = Some(cumulative);
                ProgressiveReadyState::TextReady
            }
            TensorGroup::Mtp => {
                self.runner.report.mtp_ready_ms = Some(cumulative);
                ProgressiveReadyState::TextAndMtpReady
            }
            TensorGroup::Vision => {
                self.runner.report.vision_ready_ms = Some(cumulative);
                ProgressiveReadyState::FullyReady
            }
        };
        self.runner.report.total_ready_ms = cumulative;
        self.completed[group_index] = true;
        let mut report = BootTimingReport {
            total_ready_ms: elapsed,
            io,
            bytes_read_disk: self.runner.report.bytes_read_disk - bytes_read_before,
            bytes_h2d: self.runner.report.bytes_h2d - bytes_h2d_before,
            cold_or_warm: self.runner.backend.temperature(),
            ..BootTimingReport::default()
        };
        if self.startup_report {
            report.manifest_ms = self.runner.report.manifest_ms;
            report.alloc_ms = self.runner.report.alloc_ms;
            self.startup_report = false;
        }
        match group {
            TensorGroup::Core => {
                report.core_read_ms = self.runner.report.core_read_ms - core_read_before;
                report.core_h2d_ms = self.runner.report.core_h2d_ms - core_h2d_before;
                report.text_ready_ms = Some(elapsed);
            }
            TensorGroup::Mtp => report.mtp_ready_ms = Some(elapsed),
            TensorGroup::Vision => report.vision_ready_ms = Some(elapsed),
        }
        on_ready(ready);
        self.ready_states.push(ready);
        Ok(report)
    }

    pub fn finish(mut self) -> Result<ProgressiveBoot> {
        if let Err(error) = self.runner.drain() {
            return Err(self.runner.fail_ref(error));
        }
        let report = self.runner.report;
        let bounce_pool = self.runner.ring.into_runtime_bounce_pool();
        Ok(ProgressiveBoot {
            report,
            ready_states: self.ready_states,
            bounce_pool,
        })
    }
}

impl ProgressiveSession<'static> {
    pub fn with_shared_on_numa(
        path: impl AsRef<Path>,
        backend: Arc<dyn ReadBackend>,
        sink: Arc<dyn DmaSink>,
        registrar: Arc<dyn MemoryRegistrar>,
        options: BootOptions,
        numa_node: Option<u32>,
    ) -> Result<Self> {
        Self::with_handles(
            path.as_ref(),
            BackendHandle::Shared(backend),
            SinkHandle::Shared(sink),
            registrar,
            options,
            numa_node,
        )
    }
}

pub mod raw {
    use super::ReadRequest;
    use std::fmt;
    use std::fs::File;
    use std::io;
    use std::time::{Duration, Instant};

    pub const IORING_OP_READ_FIXED: u8 = 4;
    pub const IORING_OP_READ: u8 = 22;
    pub const IORING_OFF_CQ_RING: i64 = 0x0800_0000;
    const USER_DATA: u64 = 0x4845_3230;
    const MAX_EINTR_RETRIES: usize = 4;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct EnterRequest {
        pub opcode: u8,
        pub fd: i32,
        pub offset: u64,
        pub addr: u64,
        pub len: u32,
        pub user_data: u64,
        pub buf_index: u16,
        pub min_complete: u32,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct Completion {
        pub user_data: u64,
        pub result: i32,
    }

    pub trait RingDriver: Send {
        fn sq_head(&mut self) -> io::Result<u32>;
        fn enter(&mut self, request: EnterRequest) -> io::Result<usize>;
        fn rollback(&mut self, user_data: u64) -> io::Result<()>;
        fn peek_completion(&mut self) -> io::Result<Option<Completion>>;
        fn wait_completion(
            &mut self,
            _min_complete: u32,
            _timeout: Duration,
        ) -> io::Result<Option<Completion>> {
            self.peek_completion()
        }
        fn consume_completion(&mut self, user_data: u64) -> io::Result<()>;
        fn register_buffer(&mut self, ptr: *mut u8, len: usize) -> io::Result<u16>;
        fn unregister_buffer(&mut self, index: u16) -> io::Result<()>;
    }

    #[derive(Debug)]
    pub struct RawError {
        source: io::Error,
        quarantined: bool,
    }

    impl RawError {
        fn new(source: io::Error, quarantined: bool) -> Self {
            Self {
                source,
                quarantined,
            }
        }

        pub fn kind(&self) -> io::ErrorKind {
            self.source.kind()
        }

        pub fn raw_os_error(&self) -> Option<i32> {
            self.source.raw_os_error()
        }

        pub fn as_io_error(&self) -> &io::Error {
            &self.source
        }

        pub fn is_quarantined(&self) -> bool {
            self.quarantined
        }
    }

    impl fmt::Display for RawError {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            self.source.fmt(formatter)
        }
    }

    impl std::error::Error for RawError {
        fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
            Some(&self.source)
        }
    }

    struct QuarantinedRead {
        _user_data: u64,
        _arena: super::ArenaHandle,
        _registration: Option<u16>,
    }

    struct RegisteredArena {
        id: u64,
        arena: std::sync::Weak<super::AlignedArena>,
        index: u16,
    }

    pub struct RawIoUring {
        driver: Option<Box<dyn RingDriver>>,
        next_user_data: u64,
        timeout: Duration,
        quarantined: bool,
        quarantine: Vec<QuarantinedRead>,
        registered: Option<RegisteredArena>,
    }

    impl RawIoUring {
        pub fn with_driver(driver: impl RingDriver + 'static, timeout: Duration) -> Self {
            Self {
                driver: Some(Box::new(driver)),
                next_user_data: USER_DATA,
                timeout,
                quarantined: false,
                quarantine: Vec::new(),
                registered: None,
            }
        }

        #[cfg(all(target_os = "linux", feature = "io-uring"))]
        pub fn new(entries: usize) -> io::Result<Self> {
            Ok(Self::with_driver(
                linux::LinuxDriver::new(entries)?,
                Duration::from_secs(5),
            ))
        }

        pub fn is_quarantined(&self) -> bool {
            self.quarantined
        }

        fn driver(&mut self) -> &mut dyn RingDriver {
            self.driver.as_deref_mut().expect("ring driver present")
        }

        fn quarantine_error(
            &mut self,
            source: io::Error,
            user_data: u64,
            request: &ReadRequest,
            registration: Option<u16>,
        ) -> RawError {
            self.quarantined = true;
            self.quarantine.push(QuarantinedRead {
                _user_data: user_data,
                _arena: request.arena.clone(),
                _registration: registration,
            });
            RawError::new(source, true)
        }

        fn rollback(
            &mut self,
            user_data: u64,
            request: &ReadRequest,
            registration: Option<u16>,
        ) -> Result<(), RawError> {
            if let Err(error) = self.driver().rollback(user_data) {
                return Err(self.quarantine_error(error, user_data, request, registration));
            }
            Ok(())
        }

        fn cleanup_registration(
            &mut self,
            user_data: u64,
            request: &ReadRequest,
            registration: Option<u16>,
        ) -> Result<(), RawError> {
            if let Some(index) = registration
                && let Err(error) = self.driver().unregister_buffer(index)
            {
                return Err(self.quarantine_error(error, user_data, request, Some(index)));
            }
            if registration.is_some() {
                self.registered = None;
            }
            Ok(())
        }

        fn ensure_arena_registered(
            &mut self,
            request: &ReadRequest,
        ) -> Result<(u8, u16, Option<u16>), RawError> {
            let arena_ptr = request.arena.arena_ptr();
            let arena_len = request.arena.arena_len();
            let arena_id = request.arena.arena_id();
            if let Some(reg) = &self.registered
                && reg.id == arena_id
                && reg
                    .arena
                    .upgrade()
                    .is_some_and(|live| std::sync::Arc::ptr_eq(&live, &request.arena.0))
            {
                return Ok((IORING_OP_READ_FIXED, reg.index, None));
            }
            if let Some(old) = self.registered.take() {
                self.driver()
                    .unregister_buffer(old.index)
                    .map_err(|error| RawError::new(error, false))?;
            }
            match self.driver().register_buffer(arena_ptr, arena_len) {
                Ok(index) => {
                    self.registered = Some(RegisteredArena {
                        id: arena_id,
                        arena: request.arena.weak(),
                        index,
                    });
                    Ok((IORING_OP_READ_FIXED, index, Some(index)))
                }
                Err(error)
                    if matches!(
                        error.raw_os_error(),
                        Some(code)
                            if code == libc::EINVAL
                                || code == libc::EOPNOTSUPP
                                || code == libc::ENOTSUP
                                || code == libc::ENOSYS
                                || code == libc::EPERM
                    ) =>
                {
                    Ok((IORING_OP_READ, 0, None))
                }
                Err(error) => Err(RawError::new(error, false)),
            }
        }

        pub fn read_request(
            &mut self,
            file: &File,
            request: &mut ReadRequest,
        ) -> Result<usize, RawError> {
            if self.quarantined {
                return Err(RawError::new(
                    io::Error::other("io_uring is quarantined"),
                    true,
                ));
            }
            if request.len == 0 {
                return Ok(0);
            }
            let len = u32::try_from(request.len).map_err(|_| {
                RawError::new(
                    io::Error::new(io::ErrorKind::InvalidInput, "read too large"),
                    false,
                )
            })?;
            let user_data = self.next_user_data;
            self.next_user_data = self.next_user_data.wrapping_add(1);
            let (opcode, buf_index, newly_registered) = self.ensure_arena_registered(request)?;
            let enter = EnterRequest {
                opcode,
                fd: std::os::fd::AsRawFd::as_raw_fd(file),
                offset: request.offset,
                addr: request.ptr.as_ptr() as u64,
                len,
                user_data,
                buf_index,
                min_complete: 0,
            };
            let mut eintr_retries = 0;
            let entered = loop {
                let old_head = match self.driver().sq_head() {
                    Ok(head) => head,
                    Err(error) => {
                        self.cleanup_registration(user_data, request, newly_registered)?;
                        return Err(RawError::new(error, false));
                    }
                };
                match self.driver().enter(enter) {
                    Ok(count) => break count,
                    Err(error) => {
                        let head = match self.driver().sq_head() {
                            Ok(head) => head,
                            Err(head_error) => {
                                return Err(self.quarantine_error(
                                    head_error,
                                    user_data,
                                    request,
                                    newly_registered,
                                ));
                            }
                        };
                        if head != old_head {
                            return Err(self.quarantine_error(
                                error,
                                user_data,
                                request,
                                newly_registered,
                            ));
                        }
                        if error.kind() != io::ErrorKind::WouldBlock {
                            self.rollback(user_data, request, newly_registered)?;
                        }
                        if error.raw_os_error() == Some(libc::EINTR)
                            && eintr_retries < MAX_EINTR_RETRIES
                        {
                            eintr_retries += 1;
                            continue;
                        }
                        self.cleanup_registration(user_data, request, newly_registered)?;
                        return Err(RawError::new(error, false));
                    }
                }
            };
            if entered != 1 {
                return Err(self.quarantine_error(
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("io_uring_enter returned {entered} for one submission"),
                    ),
                    user_data,
                    request,
                    newly_registered,
                ));
            }
            let deadline = Instant::now() + self.timeout;
            let completion = loop {
                match self.driver().peek_completion() {
                    Ok(Some(completion)) => break completion,
                    Ok(None) => {
                        let now = Instant::now();
                        if now >= deadline {
                            return Err(self.quarantine_error(
                                io::Error::new(
                                    io::ErrorKind::TimedOut,
                                    "timed out waiting for io_uring completion",
                                ),
                                user_data,
                                request,
                                newly_registered,
                            ));
                        }
                        match self
                            .driver()
                            .wait_completion(1, deadline.saturating_duration_since(now))
                        {
                            Ok(Some(completion)) => break completion,
                            Ok(None) => continue,
                            Err(error) => {
                                return Err(self.quarantine_error(
                                    error,
                                    user_data,
                                    request,
                                    newly_registered,
                                ));
                            }
                        }
                    }
                    Err(error) => {
                        return Err(self.quarantine_error(
                            error,
                            user_data,
                            request,
                            newly_registered,
                        ));
                    }
                }
            };
            if completion.user_data != user_data {
                return Err(self.quarantine_error(
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "io_uring completion identity mismatch",
                    ),
                    user_data,
                    request,
                    newly_registered,
                ));
            }
            if let Err(error) = self.driver().consume_completion(user_data) {
                return Err(self.quarantine_error(error, user_data, request, newly_registered));
            }
            if completion.result < 0 {
                return Err(RawError::new(
                    io::Error::from_raw_os_error(-completion.result),
                    false,
                ));
            }
            let count = completion.result as usize;
            if count != request.len {
                let error = io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "io_uring completion length {count} does not match request {}",
                        request.len
                    ),
                );
                if count > request.len {
                    return Err(self.quarantine_error(error, user_data, request, None));
                }
                return Err(RawError::new(error, false));
            }
            Ok(count)
        }
    }

    impl Drop for RawIoUring {
        fn drop(&mut self) {
            if self.quarantined {
                if let Some(driver) = self.driver.take() {
                    std::mem::forget(driver);
                }
                std::mem::forget(std::mem::take(&mut self.quarantine));
            } else if let Some(reg) = self.registered.take()
                && let Some(driver) = self.driver.as_deref_mut()
            {
                let _ = driver.unregister_buffer(reg.index);
            }
        }
    }

    #[cfg(all(target_os = "linux", feature = "io-uring"))]
    mod linux {
        use super::{Completion, EnterRequest, IORING_OFF_CQ_RING, RingDriver};
        use std::io;
        use std::os::fd::RawFd;
        use std::ptr::null_mut;
        use std::sync::atomic::{AtomicU32, Ordering};

        const IORING_OFF_SQ_RING: i64 = 0;
        const IORING_OFF_SQES: i64 = 0x1000_0000;
        const IORING_FEAT_SINGLE_MMAP: u32 = 1;
        const IORING_REGISTER_BUFFERS: u32 = 0;
        const IORING_UNREGISTER_BUFFERS: u32 = 1;

        #[repr(C)]
        #[derive(Clone, Copy, Default)]
        struct SqRingOffsets {
            head: u32,
            tail: u32,
            ring_mask: u32,
            ring_entries: u32,
            flags: u32,
            dropped: u32,
            array: u32,
            resv1: u32,
            user_addr: u64,
        }

        #[repr(C)]
        #[derive(Clone, Copy, Default)]
        struct CqRingOffsets {
            head: u32,
            tail: u32,
            ring_mask: u32,
            ring_entries: u32,
            overflow: u32,
            cqes: u32,
            flags: u32,
            resv1: u32,
            user_addr: u64,
        }

        #[repr(C)]
        #[derive(Clone, Copy, Default)]
        struct IoUringParams {
            sq_entries: u32,
            cq_entries: u32,
            flags: u32,
            sq_thread_cpu: u32,
            sq_thread_idle: u32,
            features: u32,
            wq_fd: u32,
            resv: [u32; 3],
            sq_off: SqRingOffsets,
            cq_off: CqRingOffsets,
        }

        #[repr(C)]
        #[derive(Clone, Copy, Default)]
        struct IoUringSqe {
            opcode: u8,
            flags: u8,
            ioprio: u16,
            fd: i32,
            off: u64,
            addr: u64,
            len: u32,
            rw: u32,
            user_data: u64,
            buf_index: u16,
            personality: u16,
            splice_fd_in: i32,
            addr2: u64,
            pad2: u64,
        }

        #[repr(C)]
        #[derive(Clone, Copy, Default)]
        struct IoUringCqe {
            user_data: u64,
            res: i32,
            flags: u32,
        }

        const _: [(); 64] = [(); size_of::<IoUringSqe>()];
        const _: [(); 16] = [(); size_of::<IoUringCqe>()];
        const _: [(); 120] = [(); size_of::<IoUringParams>()];

        #[derive(Clone, Copy)]
        struct PendingEnter {
            tail: u32,
            user_data: u64,
        }

        pub struct LinuxDriver {
            fd: RawFd,
            params: IoUringParams,
            sq_ptr: *mut u8,
            sq_len: usize,
            cq_ptr: *mut u8,
            cq_len: usize,
            sqes_ptr: *mut u8,
            sqes_len: usize,
            single_mmap: bool,
            pending: Option<PendingEnter>,
        }

        unsafe impl Send for LinuxDriver {}

        impl LinuxDriver {
            pub fn new(entries: usize) -> io::Result<Self> {
                let entries = u32::try_from(entries)
                    .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "queue too large"))?;
                let mut params = IoUringParams::default();
                let fd = unsafe {
                    libc::syscall(libc::SYS_io_uring_setup, entries, &mut params) as RawFd
                };
                if fd < 0 {
                    return Err(io::Error::last_os_error());
                }
                let mut ring = Self {
                    fd,
                    params,
                    sq_ptr: null_mut(),
                    sq_len: 0,
                    cq_ptr: null_mut(),
                    cq_len: 0,
                    sqes_ptr: null_mut(),
                    sqes_len: 0,
                    single_mmap: false,
                    pending: None,
                };
                ring.map_rings()?;
                Ok(ring)
            }

            fn map_rings(&mut self) -> io::Result<()> {
                self.sq_len = ring_len(
                    self.params.sq_off.array,
                    self.params.sq_entries,
                    size_of::<u32>(),
                )?;
                self.cq_len = ring_len(
                    self.params.cq_off.cqes,
                    self.params.cq_entries,
                    size_of::<IoUringCqe>(),
                )?;
                self.sqes_len = (self.params.sq_entries as usize)
                    .checked_mul(size_of::<IoUringSqe>())
                    .ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, "SQE size overflow")
                    })?;
                self.single_mmap = self.params.features & IORING_FEAT_SINGLE_MMAP != 0;
                if self.single_mmap {
                    let len = self.sq_len.max(self.cq_len);
                    self.sq_ptr = map_region(self.fd, len, IORING_OFF_SQ_RING)?;
                    self.sq_len = len;
                    self.cq_ptr = self.sq_ptr;
                    self.cq_len = len;
                } else {
                    self.sq_ptr = map_region(self.fd, self.sq_len, IORING_OFF_SQ_RING)?;
                    self.cq_ptr = map_region(self.fd, self.cq_len, IORING_OFF_CQ_RING)?;
                }
                self.sqes_ptr = map_region(self.fd, self.sqes_len, IORING_OFF_SQES)?;
                Ok(())
            }
        }

        impl RingDriver for LinuxDriver {
            fn sq_head(&mut self) -> io::Result<u32> {
                Ok(unsafe {
                    atomic_at(self.sq_ptr, self.params.sq_off.head).load(Ordering::Acquire)
                })
            }

            fn enter(&mut self, request: EnterRequest) -> io::Result<usize> {
                let (head, tail, mask) = unsafe {
                    (
                        atomic_at(self.sq_ptr, self.params.sq_off.head).load(Ordering::Acquire),
                        atomic_at(self.sq_ptr, self.params.sq_off.tail).load(Ordering::Acquire),
                        *self
                            .sq_ptr
                            .add(self.params.sq_off.ring_mask as usize)
                            .cast::<u32>(),
                    )
                };
                if tail.wrapping_sub(head) >= self.params.sq_entries {
                    return Err(io::Error::new(
                        io::ErrorKind::WouldBlock,
                        "io_uring submission queue is full",
                    ));
                }
                let index = tail & mask;
                let sqe = unsafe { self.sqes_ptr.cast::<IoUringSqe>().add(index as usize) };
                unsafe {
                    std::ptr::write_bytes(sqe, 0, 1);
                    (*sqe).opcode = request.opcode;
                    (*sqe).fd = request.fd;
                    (*sqe).off = request.offset;
                    (*sqe).addr = request.addr;
                    (*sqe).len = request.len;
                    (*sqe).user_data = request.user_data;
                    (*sqe).buf_index = request.buf_index;
                    let array = self
                        .sq_ptr
                        .add(self.params.sq_off.array as usize)
                        .cast::<u32>();
                    array.add(index as usize).write(index);
                    atomic_at(self.sq_ptr, self.params.sq_off.tail)
                        .store(tail.wrapping_add(1), Ordering::Release);
                }
                self.pending = Some(PendingEnter {
                    tail,
                    user_data: request.user_data,
                });
                let entered = unsafe {
                    libc::syscall(
                        libc::SYS_io_uring_enter,
                        self.fd,
                        1usize,
                        request.min_complete as usize,
                        0u32,
                        std::ptr::null::<libc::sigset_t>(),
                        0usize,
                    )
                };
                if entered < 0 {
                    Err(io::Error::last_os_error())
                } else {
                    Ok(entered as usize)
                }
            }

            fn rollback(&mut self, user_data: u64) -> io::Result<()> {
                let pending = self.pending.take().ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "no submission to roll back")
                })?;
                if pending.user_data != user_data {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "submission identity mismatch during rollback",
                    ));
                }
                let tail = unsafe {
                    atomic_at(self.sq_ptr, self.params.sq_off.tail).load(Ordering::Acquire)
                };
                if tail != pending.tail.wrapping_add(1) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "submission tail changed during rollback",
                    ));
                }
                unsafe {
                    atomic_at(self.sq_ptr, self.params.sq_off.tail)
                        .store(pending.tail, Ordering::Release);
                }
                Ok(())
            }

            fn peek_completion(&mut self) -> io::Result<Option<Completion>> {
                let (head, tail, mask) = unsafe {
                    (
                        atomic_at(self.cq_ptr, self.params.cq_off.head).load(Ordering::Acquire),
                        atomic_at(self.cq_ptr, self.params.cq_off.tail).load(Ordering::Acquire),
                        *self
                            .cq_ptr
                            .add(self.params.cq_off.ring_mask as usize)
                            .cast::<u32>(),
                    )
                };
                if head == tail {
                    return Ok(None);
                }
                let cqe = unsafe {
                    *self
                        .cq_ptr
                        .add(self.params.cq_off.cqes as usize)
                        .cast::<IoUringCqe>()
                        .add((head & mask) as usize)
                };
                Ok(Some(Completion {
                    user_data: cqe.user_data,
                    result: cqe.res,
                }))
            }

            fn wait_completion(
                &mut self,
                min_complete: u32,
                timeout: std::time::Duration,
            ) -> io::Result<Option<Completion>> {
                const IORING_ENTER_GETEVENTS: u32 = 1;
                const IORING_ENTER_EXT_ARG: u32 = 8;

                #[repr(C)]
                struct KernelTimespec {
                    tv_sec: i64,
                    tv_nsec: i64,
                }

                #[repr(C)]
                struct GetEventsArg {
                    sigmask: u64,
                    sigmask_sz: u32,
                    pad: u32,
                    ts: u64,
                }

                if let Some(cqe) = self.peek_completion()? {
                    return Ok(Some(cqe));
                }
                let ts = KernelTimespec {
                    tv_sec: timeout.as_secs() as i64,
                    tv_nsec: timeout.subsec_nanos() as i64,
                };
                let arg = GetEventsArg {
                    sigmask: 0,
                    sigmask_sz: 0,
                    pad: 0,
                    ts: (&ts as *const KernelTimespec) as u64,
                };
                let entered = unsafe {
                    libc::syscall(
                        libc::SYS_io_uring_enter,
                        self.fd,
                        0usize,
                        min_complete as usize,
                        IORING_ENTER_GETEVENTS | IORING_ENTER_EXT_ARG,
                        &arg as *const GetEventsArg,
                        size_of::<GetEventsArg>(),
                    )
                };
                if entered < 0 {
                    let error = io::Error::last_os_error();
                    if matches!(error.raw_os_error(), Some(code) if code == libc::EINTR || code == libc::ETIME)
                    {
                        return self.peek_completion();
                    }
                    return Err(error);
                }
                self.peek_completion()
            }

            fn consume_completion(&mut self, user_data: u64) -> io::Result<()> {
                let (head, tail, mask) = unsafe {
                    (
                        atomic_at(self.cq_ptr, self.params.cq_off.head).load(Ordering::Acquire),
                        atomic_at(self.cq_ptr, self.params.cq_off.tail).load(Ordering::Acquire),
                        *self
                            .cq_ptr
                            .add(self.params.cq_off.ring_mask as usize)
                            .cast::<u32>(),
                    )
                };
                if head == tail {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "io_uring completion disappeared",
                    ));
                }
                let cqe = unsafe {
                    *self
                        .cq_ptr
                        .add(self.params.cq_off.cqes as usize)
                        .cast::<IoUringCqe>()
                        .add((head & mask) as usize)
                };
                if cqe.user_data != user_data {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "io_uring completion changed before consumption",
                    ));
                }
                unsafe {
                    atomic_at(self.cq_ptr, self.params.cq_off.head)
                        .store(head.wrapping_add(1), Ordering::Release);
                }
                Ok(())
            }

            fn register_buffer(&mut self, ptr: *mut u8, len: usize) -> io::Result<u16> {
                let vector = libc::iovec {
                    iov_base: ptr.cast(),
                    iov_len: len,
                };
                let result = unsafe {
                    libc::syscall(
                        libc::SYS_io_uring_register,
                        self.fd,
                        IORING_REGISTER_BUFFERS,
                        &vector,
                        1usize,
                    )
                };
                if result < 0 {
                    Err(io::Error::last_os_error())
                } else {
                    Ok(0)
                }
            }

            fn unregister_buffer(&mut self, index: u16) -> io::Result<()> {
                if index != 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "invalid fixed buffer index",
                    ));
                }
                let result = unsafe {
                    libc::syscall(
                        libc::SYS_io_uring_register,
                        self.fd,
                        IORING_UNREGISTER_BUFFERS,
                        std::ptr::null::<libc::iovec>(),
                        0usize,
                    )
                };
                if result < 0 {
                    Err(io::Error::last_os_error())
                } else {
                    Ok(())
                }
            }
        }

        impl Drop for LinuxDriver {
            fn drop(&mut self) {
                unsafe {
                    if !self.sqes_ptr.is_null() {
                        libc::munmap(self.sqes_ptr.cast(), self.sqes_len);
                    }
                    if !self.single_mmap && !self.cq_ptr.is_null() {
                        libc::munmap(self.cq_ptr.cast(), self.cq_len);
                    }
                    if !self.sq_ptr.is_null() {
                        libc::munmap(self.sq_ptr.cast(), self.sq_len);
                    }
                    libc::close(self.fd);
                }
            }
        }

        fn ring_len(offset: u32, entries: u32, element_size: usize) -> io::Result<usize> {
            (offset as usize)
                .checked_add(
                    (entries as usize)
                        .checked_mul(element_size)
                        .ok_or_else(|| {
                            io::Error::new(io::ErrorKind::InvalidData, "ring size overflow")
                        })?,
                )
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "ring size overflow"))
        }

        fn map_region(fd: RawFd, len: usize, offset: i64) -> io::Result<*mut u8> {
            let pointer = unsafe {
                libc::mmap(
                    null_mut(),
                    len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED,
                    fd,
                    offset,
                )
            };
            if pointer == libc::MAP_FAILED {
                Err(io::Error::last_os_error())
            } else {
                Ok(pointer.cast())
            }
        }

        unsafe fn atomic_at<'a>(base: *mut u8, offset: u32) -> &'a AtomicU32 {
            unsafe { &*base.add(offset as usize).cast::<AtomicU32>() }
        }
    }
}
