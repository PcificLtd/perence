use std::collections::HashMap;
#[cfg(target_os = "linux")]
use std::collections::VecDeque;
use std::path::PathBuf;
#[cfg(target_os = "linux")]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};

use crate::model_config::{ParallelMode, PrecisionProfile};
use crate::ncbin::{NcbinManifest, Section};

#[cfg(target_os = "linux")]
use std::io::Write;
#[cfg(target_os = "linux")]
use std::mem::{size_of, size_of_val};
#[cfg(unix)]
use std::os::fd::OwnedFd;
#[cfg(target_os = "linux")]
use std::os::fd::{AsRawFd, FromRawFd};
#[cfg(target_os = "linux")]
use std::os::unix::net::{UnixListener, UnixStream};

#[derive(Debug)]
pub enum AllocationHandle {
    Token(u64),
    #[cfg(unix)]
    Fd(OwnedFd),
}

pub trait KeeperAllocation: Send + Sync {
    fn verify_payload(&self, manifest: &WeightKeeperManifest) -> Result<()>;
    fn export_handle(&self) -> Result<AllocationHandle>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeeperState {
    Packing,
    Ready,
    Draining,
    Retired,
}

const fn default_world_size() -> u32 {
    2
}

const fn default_section() -> Section {
    Section::Main
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightKeeperManifest {
    pub rank: u32,
    #[serde(default = "default_world_size")]
    pub world_size: u32,
    #[serde(default = "default_section")]
    pub section: Section,
    pub weights_fingerprint: String,
    pub payload_sha256: String,
    pub total_payload_bytes: u64,
    pub precision_profile: PrecisionProfile,
    pub parallel_mode: ParallelMode,
}

impl WeightKeeperManifest {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.world_size == 1 || self.world_size == 2,
            "world_size must be 1 or 2"
        );
        ensure!(self.rank < self.world_size, "rank is outside world_size");
        ensure!(
            self.total_payload_bytes > 0,
            "weight payload cannot be empty"
        );
        ensure!(
            valid_hash(&self.weights_fingerprint),
            "invalid weights fingerprint"
        );
        ensure!(valid_hash(&self.payload_sha256), "invalid payload SHA-256");
        Ok(())
    }
}

fn valid_hash(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

impl From<&NcbinManifest> for WeightKeeperManifest {
    fn from(manifest: &NcbinManifest) -> Self {
        Self {
            rank: manifest.rank,
            world_size: manifest.world_size,
            section: manifest.section,
            weights_fingerprint: manifest.weights_fingerprint.clone(),
            payload_sha256: manifest.payload_sha256.clone(),
            total_payload_bytes: manifest.total_payload_bytes,
            precision_profile: manifest.precision_profile,
            parallel_mode: manifest.parallel_mode,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum ImageRole {
    Main,
    Mtp,
    Vision,
    Combined,
}

impl From<Section> for ImageRole {
    fn from(section: Section) -> Self {
        match section {
            Section::Main => Self::Main,
            Section::Mtp => Self::Mtp,
            Section::Vision => Self::Vision,
            Section::Combined => Self::Combined,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct KeeperKey {
    rank: u32,
    world_size: u32,
    role: ImageRole,
}

impl KeeperKey {
    fn new(manifest: &WeightKeeperManifest) -> Self {
        Self {
            rank: manifest.rank,
            world_size: manifest.world_size,
            role: manifest.section.into(),
        }
    }
}

struct KeeperEntry {
    manifest: WeightKeeperManifest,
    generation: u64,
    allocation: Arc<dyn KeeperAllocation>,
    state: Mutex<KeeperState>,
    clients: AtomicUsize,
}

impl KeeperEntry {
    fn new(
        manifest: WeightKeeperManifest,
        generation: u64,
        allocation: Arc<dyn KeeperAllocation>,
    ) -> Self {
        Self {
            manifest,
            generation,
            allocation,
            state: Mutex::new(KeeperState::Ready),
            clients: AtomicUsize::new(0),
        }
    }
}

#[derive(Default)]
struct RankSlot {
    current: Option<Arc<KeeperEntry>>,
    draining: Vec<Arc<KeeperEntry>>,
}

#[derive(Default)]
struct KeeperInner {
    ranks: HashMap<KeeperKey, RankSlot>,
}

pub struct WeightKeeper {
    inner: Arc<Mutex<KeeperInner>>,
    next_generation: AtomicU64,
}

impl Default for WeightKeeper {
    fn default() -> Self {
        Self::new()
    }
}

impl WeightKeeper {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(KeeperInner::default())),
            next_generation: AtomicU64::new(1),
        }
    }

    pub fn publish(
        &self,
        manifest: WeightKeeperManifest,
        allocation: Arc<dyn KeeperAllocation>,
    ) -> Result<u64> {
        manifest.validate()?;
        allocation
            .verify_payload(&manifest)
            .context("weight payload verification failed")?;
        let generation = self.next_generation.fetch_add(1, Ordering::Relaxed);
        let entry = Arc::new(KeeperEntry::new(manifest, generation, allocation));
        let key = KeeperKey::new(&entry.manifest);
        let mut inner = lock(&self.inner);
        let slot = inner.ranks.entry(key).or_default();
        let previous = slot.current.replace(entry);
        let retired = if let Some(previous) = previous {
            drain(previous, &mut slot.draining)
        } else {
            None
        };
        drop(inner);
        drop(retired);
        Ok(generation)
    }

    pub fn import(&self, manifest: &WeightKeeperManifest) -> Result<WeightImport> {
        let started = Instant::now();
        manifest.validate()?;
        let key = KeeperKey::new(manifest);
        let entry = {
            let mut inner = lock(&self.inner);
            let slot = inner
                .ranks
                .get_mut(&key)
                .context("weight keeper has no allocation for this rank and section")?;
            let entry = slot
                .current
                .as_ref()
                .cloned()
                .context("weight keeper has no ready allocation for this rank and section")?;
            ensure!(
                &entry.manifest == manifest,
                "weight keeper manifest mismatch for rank {} section {:?}",
                manifest.rank,
                manifest.section
            );
            ensure!(
                *lock(&entry.state) == KeeperState::Ready,
                "weight keeper allocation is not ready"
            );
            entry.clients.fetch_add(1, Ordering::AcqRel);
            entry
        };
        let lease = LocalLease {
            inner: Arc::clone(&self.inner),
            entry: Arc::clone(&entry),
            key,
        };
        let handle = match entry.allocation.export_handle() {
            Ok(handle) => handle,
            Err(error) => {
                drop(lease);
                return Err(error);
            }
        };
        let import_latency = started.elapsed();

        Ok(WeightImport {
            manifest: entry.manifest.clone(),
            generation: entry.generation,
            handle,
            import_latency,
            lease: Box::new(lease),
        })
    }
}

fn drain(
    entry: Arc<KeeperEntry>,
    draining: &mut Vec<Arc<KeeperEntry>>,
) -> Option<Arc<KeeperEntry>> {
    let mut state = lock(&entry.state);
    if entry.clients.load(Ordering::Acquire) == 0 {
        *state = KeeperState::Retired;
        drop(state);
        Some(entry)
    } else {
        *state = KeeperState::Draining;
        drop(state);
        draining.push(entry);
        None
    }
}

pub trait WeightKeeperClient: Send + Sync {
    fn import(&self, manifest: &WeightKeeperManifest) -> Result<WeightImport>;
}

trait Lease: Send + Sync {
    fn state(&self) -> KeeperState;
    fn clients(&self) -> usize;
}

struct LocalLease {
    inner: Arc<Mutex<KeeperInner>>,
    entry: Arc<KeeperEntry>,
    key: KeeperKey,
}

impl Lease for LocalLease {
    fn state(&self) -> KeeperState {
        *lock(&self.entry.state)
    }

    fn clients(&self) -> usize {
        self.entry.clients.load(Ordering::Acquire)
    }
}

impl Drop for LocalLease {
    fn drop(&mut self) {
        let mut retired = None;
        let mut inner = lock(&self.inner);
        let remaining = self.entry.clients.fetch_sub(1, Ordering::AcqRel) - 1;
        if remaining == 0
            && let Some(slot) = inner.ranks.get_mut(&self.key)
        {
            let mut state = lock(&self.entry.state);
            if *state == KeeperState::Draining {
                *state = KeeperState::Retired;
                if let Some(pos) = slot
                    .draining
                    .iter()
                    .position(|item| item.generation == self.entry.generation)
                {
                    retired = Some(slot.draining.swap_remove(pos));
                }
            }
        }
        drop(inner);
        drop(retired);
    }
}

pub struct WeightImport {
    pub manifest: WeightKeeperManifest,
    pub generation: u64,
    pub handle: AllocationHandle,
    pub import_latency: Duration,
    lease: Box<dyn Lease>,
}

impl WeightImport {
    pub fn keeper_state(&self) -> KeeperState {
        self.lease.state()
    }

    pub fn keeper_clients(&self) -> usize {
        self.lease.clients()
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(target_os = "linux")]
#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum KeeperRequest {
    Import { manifest: WeightKeeperManifest },
    Release { rank: u32, generation: u64 },
    Status { rank: u32, generation: u64 },
    Ping,
}

#[cfg(target_os = "linux")]
#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum KeeperResponse {
    Imported {
        manifest: WeightKeeperManifest,
        generation: u64,
        handle: WireHandle,
    },
    Released,
    Status {
        state: KeeperState,
        clients: usize,
    },
    Pong,
    Error {
        message: String,
    },
}

#[cfg(target_os = "linux")]
#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum WireHandle {
    Token(u64),
    Fd,
}

#[cfg(target_os = "linux")]
impl WireHandle {
    fn from_handle(handle: &AllocationHandle) -> Self {
        match handle {
            AllocationHandle::Token(token) => Self::Token(*token),
            AllocationHandle::Fd(_) => Self::Fd,
        }
    }

    fn fd(handle: &AllocationHandle) -> Option<&OwnedFd> {
        match handle {
            AllocationHandle::Token(_) => None,
            AllocationHandle::Fd(fd) => Some(fd),
        }
    }
}

#[cfg(target_os = "linux")]
#[derive(Default)]
struct DaemonState {
    shutdown: bool,
    active: HashMap<u64, UnixStream>,
}

#[cfg(target_os = "linux")]
pub struct UnixKeeperDaemon {
    keeper: Arc<WeightKeeper>,
    listener: UnixListener,
    socket_path: PathBuf,
    state: Arc<Mutex<DaemonState>>,
    shutdown_flag: Arc<AtomicBool>,
}

#[cfg(target_os = "linux")]
pub struct UnixKeeperShutdown {
    socket_path: PathBuf,
    state: Arc<Mutex<DaemonState>>,
    shutdown_flag: Arc<AtomicBool>,
}

#[cfg(target_os = "linux")]
impl UnixKeeperShutdown {
    pub fn shutdown(&self) {
        let streams: Vec<UnixStream> = {
            let mut state = lock(&self.state);
            state.shutdown = true;
            self.shutdown_flag.store(true, Ordering::Release);
            state
                .active
                .values()
                .filter_map(|stream| stream.try_clone().ok())
                .collect()
        };
        let _ = UnixStream::connect(&self.socket_path);
        for stream in streams {
            let _ = stream.shutdown(std::net::Shutdown::Both);
        }
    }
}

#[cfg(target_os = "linux")]
impl UnixKeeperDaemon {
    pub fn bind(keeper: Arc<WeightKeeper>, socket_path: impl Into<PathBuf>) -> Result<Self> {
        let socket_path = socket_path.into();
        let listener = UnixListener::bind(&socket_path).with_context(|| {
            format!(
                "failed to bind weight keeper socket {}",
                socket_path.display()
            )
        })?;
        use std::os::unix::fs::PermissionsExt;
        if let Err(error) =
            std::fs::set_permissions(&socket_path, std::fs::Permissions::from_mode(0o600))
        {
            let _ = std::fs::remove_file(&socket_path);
            return Err(error).context("failed to restrict weight keeper socket permissions");
        }
        listener.set_nonblocking(true)?;
        Ok(Self {
            keeper,
            listener,
            socket_path,
            state: Arc::new(Mutex::new(DaemonState::default())),
            shutdown_flag: Arc::new(AtomicBool::new(false)),
        })
    }

    pub fn shutdown_handle(&self) -> UnixKeeperShutdown {
        UnixKeeperShutdown {
            socket_path: self.socket_path.clone(),
            state: Arc::clone(&self.state),
            shutdown_flag: Arc::clone(&self.shutdown_flag),
        }
    }

    pub fn run(self) -> Result<()> {
        const MAX_CLIENTS: usize = 64;
        const POLL_TIMEOUT_MS: libc::c_int = 50;

        let mut clients: HashMap<u64, ClientSession> = HashMap::new();
        let mut next_connection = 0u64;
        loop {
            if self.shutdown_flag.load(Ordering::Acquire) {
                break;
            }
            let mut pollfds = Vec::with_capacity(clients.len() + 1);
            let mut fd_ids = Vec::with_capacity(clients.len());
            pollfds.push(libc::pollfd {
                fd: self.listener.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            });
            for (&id, client) in &clients {
                let events = if client.has_pending_writes() {
                    libc::POLLIN | libc::POLLOUT
                } else {
                    libc::POLLIN
                };
                pollfds.push(libc::pollfd {
                    fd: client.stream.as_raw_fd(),
                    events,
                    revents: 0,
                });
                fd_ids.push(id);
            }
            let ready = unsafe {
                libc::poll(
                    pollfds.as_mut_ptr(),
                    pollfds.len() as libc::nfds_t,
                    POLL_TIMEOUT_MS,
                )
            };
            if ready < 0 {
                let error = std::io::Error::last_os_error();
                if error.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(error).context("weight keeper poll failed");
            }
            if pollfds[0].revents & libc::POLLIN != 0 {
                loop {
                    match self.listener.accept() {
                        Ok((stream, _)) => {
                            let connection_id = next_connection;
                            next_connection = next_connection
                                .checked_add(1)
                                .context("weight keeper connection ID overflow")?;
                            if clients.len() >= MAX_CLIENTS {
                                let mut rejected = stream;
                                let _ =
                                    send_error(&mut rejected, "weight keeper client limit reached");
                                continue;
                            }
                            let _ = stream.set_nonblocking(true);
                            let active_stream = stream.try_clone()?;
                            {
                                let mut state = lock(&self.state);
                                if state.shutdown {
                                    let _ = stream.shutdown(std::net::Shutdown::Both);
                                    break;
                                }
                                state.active.insert(connection_id, active_stream);
                            }
                            clients.insert(connection_id, ClientSession::new(stream));
                        }
                        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => break,
                        Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                        Err(error) => {
                            if self.shutdown_flag.load(Ordering::Acquire) {
                                break;
                            }
                            return Err(error).context("weight keeper accept failed");
                        }
                    }
                }
            }
            let mut closed = Vec::new();
            for (slot, &id) in fd_ids.iter().enumerate() {
                let revents = pollfds[slot + 1].revents;
                if revents == 0 {
                    continue;
                }
                let Some(client) = clients.get_mut(&id) else {
                    continue;
                };
                if revents & (libc::POLLHUP | libc::POLLERR | libc::POLLNVAL) != 0
                    && revents & libc::POLLIN == 0
                {
                    closed.push(id);
                    continue;
                }
                if revents & libc::POLLOUT != 0
                    && let Err(error) = client.flush_writes()
                {
                    if !self.shutdown_flag.load(Ordering::Acquire) {
                        eprintln!("weight keeper client write failed: {error:#}");
                    }
                    closed.push(id);
                    continue;
                }
                if revents & libc::POLLIN != 0
                    && let Err(error) = client.drive(&self.keeper)
                {
                    if !self.shutdown_flag.load(Ordering::Acquire) {
                        eprintln!("weight keeper client disconnected: {error:#}");
                    }
                    closed.push(id);
                    continue;
                }
                if client.closed && !client.has_pending_writes() {
                    closed.push(id);
                }
            }
            if !closed.is_empty() {
                let mut state = lock(&self.state);
                for id in closed {
                    clients.remove(&id);
                    state.active.remove(&id);
                }
            }
        }
        clients.clear();
        lock(&self.state).active.clear();
        Ok(())
    }
}

#[cfg(target_os = "linux")]
struct PendingWrite {
    data: Vec<u8>,
    offset: usize,
    fd: Option<OwnedFd>,
}

#[cfg(target_os = "linux")]
struct ClientSession {
    stream: UnixStream,
    read_buf: Vec<u8>,
    received_fds: Vec<OwnedFd>,
    write_queue: VecDeque<PendingWrite>,
    imports: HashMap<(u32, u64), WeightImport>,
    closed: bool,
}

#[cfg(target_os = "linux")]
impl ClientSession {
    fn new(stream: UnixStream) -> Self {
        Self {
            stream,
            read_buf: Vec::new(),
            received_fds: Vec::new(),
            write_queue: VecDeque::new(),
            imports: HashMap::new(),
            closed: false,
        }
    }

    fn has_pending_writes(&self) -> bool {
        !self.write_queue.is_empty()
    }

    fn queue_response<T: Serialize>(&mut self, message: &T, fd: Option<&OwnedFd>) -> Result<()> {
        ensure!(
            self.write_queue.len() < MAX_CONNECTION_IMPORTS,
            "weight keeper outbound queue limit reached"
        );
        let mut data = serde_json::to_vec(message)?;
        ensure!(
            data.len() < MAX_MESSAGE_BYTES,
            "weight keeper message exceeds {} bytes",
            MAX_MESSAGE_BYTES
        );
        data.push(b'\n');
        let owned_fd = match fd {
            Some(fd) => Some(fd.try_clone().context("clone SCM_RIGHTS fd")?),
            None => None,
        };
        self.write_queue.push_back(PendingWrite {
            data,
            offset: 0,
            fd: owned_fd,
        });
        self.flush_writes()
    }

    fn queue_error(&mut self, message: &str) -> Result<()> {
        self.queue_response(
            &KeeperResponse::Error {
                message: message.to_owned(),
            },
            None,
        )
    }

    fn flush_writes(&mut self) -> Result<()> {
        while let Some(front) = self.write_queue.front_mut() {
            if let Some(fd) = front.fd.take() {
                let mut byte = front.data[0];
                let mut iov = libc::iovec {
                    iov_base: (&mut byte as *mut u8).cast(),
                    iov_len: 1,
                };
                let mut control = [0usize; 8];
                let mut header: libc::msghdr = unsafe { std::mem::zeroed() };
                header.msg_iov = &mut iov;
                header.msg_iovlen = 1;
                header.msg_control = control.as_mut_ptr().cast();
                header.msg_controllen =
                    unsafe { libc::CMSG_SPACE(size_of::<libc::c_int>() as u32) } as usize;
                unsafe {
                    let cmsg = libc::CMSG_FIRSTHDR(&header);
                    if cmsg.is_null() {
                        front.fd = Some(fd);
                        bail!("failed to allocate SCM_RIGHTS header");
                    }
                    (*cmsg).cmsg_level = libc::SOL_SOCKET;
                    (*cmsg).cmsg_type = libc::SCM_RIGHTS;
                    (*cmsg).cmsg_len = libc::CMSG_LEN(size_of::<libc::c_int>() as u32) as _;
                    libc::CMSG_DATA(cmsg)
                        .cast::<libc::c_int>()
                        .write(fd.as_raw_fd());
                }
                let sent = loop {
                    let result = unsafe {
                        libc::sendmsg(
                            self.stream.as_raw_fd(),
                            &header,
                            libc::MSG_DONTWAIT | libc::MSG_NOSIGNAL,
                        )
                    };
                    if result < 0 {
                        let error = std::io::Error::last_os_error();
                        if error.kind() == std::io::ErrorKind::Interrupted {
                            continue;
                        }
                        if error.kind() == std::io::ErrorKind::WouldBlock {
                            front.fd = Some(fd);
                            return Ok(());
                        }
                        return Err(error).context("SCM_RIGHTS send failed");
                    }
                    break result;
                };
                ensure!(sent == 1, "partial SCM_RIGHTS header send");
                front.offset = 1;
            }
            while front.offset < front.data.len() {
                let slice = &front.data[front.offset..];
                let mut iov = libc::iovec {
                    iov_base: slice.as_ptr().cast_mut().cast(),
                    iov_len: slice.len(),
                };
                let mut header: libc::msghdr = unsafe { std::mem::zeroed() };
                header.msg_iov = &mut iov;
                header.msg_iovlen = 1;
                let sent = unsafe {
                    libc::sendmsg(
                        self.stream.as_raw_fd(),
                        &header,
                        libc::MSG_DONTWAIT | libc::MSG_NOSIGNAL,
                    )
                };
                if sent < 0 {
                    let error = std::io::Error::last_os_error();
                    if error.kind() == std::io::ErrorKind::Interrupted {
                        continue;
                    }
                    if error.kind() == std::io::ErrorKind::WouldBlock {
                        return Ok(());
                    }
                    return Err(error).context("weight keeper write failed");
                }
                ensure!(sent > 0, "weight keeper write returned zero bytes");
                front.offset = front
                    .offset
                    .checked_add(sent as usize)
                    .context("weight keeper write offset overflow")?;
            }
            self.write_queue.pop_front();
        }
        Ok(())
    }

    fn drive(&mut self, keeper: &WeightKeeper) -> Result<()> {
        loop {
            let remaining = MAX_MESSAGE_BYTES
                .checked_sub(self.read_buf.len())
                .context("weight keeper message length overflow")?;
            ensure!(
                remaining > 0,
                "weight keeper message exceeds {} bytes",
                MAX_MESSAGE_BYTES
            );
            let chunk_len = remaining.min(4096);
            let mut chunk = [0u8; 4096];
            let mut iov = libc::iovec {
                iov_base: chunk.as_mut_ptr().cast(),
                iov_len: chunk_len,
            };
            let mut control = [0usize; 8];
            let mut header: libc::msghdr = unsafe { std::mem::zeroed() };
            header.msg_iov = &mut iov;
            header.msg_iovlen = 1;
            header.msg_control = control.as_mut_ptr().cast();
            header.msg_controllen = size_of_val(&control);
            let received =
                unsafe { libc::recvmsg(self.stream.as_raw_fd(), &mut header, libc::MSG_DONTWAIT) };
            if received < 0 {
                let error = std::io::Error::last_os_error();
                if error.kind() == std::io::ErrorKind::WouldBlock {
                    return Ok(());
                }
                if error.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(error).context("weight keeper receive failed");
            }
            let received = usize::try_from(received)?;
            drain_scm_rights(&header, &mut self.received_fds)?;
            ensure!(received <= chunk_len, "weight keeper receive overflow");
            ensure!(
                header.msg_flags & (libc::MSG_CTRUNC | libc::MSG_TRUNC) == 0,
                "truncated weight keeper message or ancillary data"
            );
            if received == 0 {
                self.closed = true;
                if !self.read_buf.is_empty() {
                    bail!("weight keeper closed in the middle of a message");
                }
                return Ok(());
            }
            self.read_buf.extend_from_slice(&chunk[..received]);
            if self.read_buf.contains(&b'\n') {
                ensure!(
                    self.read_buf.last() == Some(&b'\n'),
                    "pipelined weight keeper messages are not supported"
                );
                let bytes = std::mem::take(&mut self.read_buf);
                let has_fd = !self.received_fds.is_empty();
                self.received_fds.clear();
                self.handle_message(keeper, &bytes, has_fd)?;
                if self.closed {
                    return Ok(());
                }
            }
        }
    }

    fn handle_message(&mut self, keeper: &WeightKeeper, bytes: &[u8], has_fd: bool) -> Result<()> {
        if has_fd {
            self.queue_error("client requests must not include FDs")?;
            self.closed = true;
            return Ok(());
        }
        let request = match serde_json::from_slice::<KeeperRequest>(bytes) {
            Ok(request) => request,
            Err(error) => {
                self.queue_error(&format!("invalid request: {error}"))?;
                return Ok(());
            }
        };
        match request {
            KeeperRequest::Import { manifest } => {
                if self.imports.len() >= MAX_CONNECTION_IMPORTS {
                    self.queue_error("connection import limit reached")?;
                    return Ok(());
                }
                let rank = manifest.rank;
                match keeper.import(&manifest) {
                    Ok(imported) => {
                        let key = (rank, imported.generation);
                        if self.imports.contains_key(&key) {
                            self.queue_error("duplicate import generation")?;
                            return Ok(());
                        }
                        let response = KeeperResponse::Imported {
                            manifest: imported.manifest.clone(),
                            generation: imported.generation,
                            handle: WireHandle::from_handle(&imported.handle),
                        };
                        self.queue_response(&response, WireHandle::fd(&imported.handle))?;
                        self.imports.insert(key, imported);
                    }
                    Err(error) => self.queue_error(&format!("{error:#}"))?,
                }
            }
            KeeperRequest::Release { rank, generation } => {
                if let Some(imported) = self.imports.remove(&(rank, generation)) {
                    drop(imported);
                    self.queue_response(&KeeperResponse::Released, None)?;
                } else {
                    self.queue_error("unknown import generation")?;
                }
            }
            KeeperRequest::Status { rank, generation } => {
                if let Some(imported) = self.imports.get(&(rank, generation)) {
                    self.queue_response(
                        &KeeperResponse::Status {
                            state: imported.keeper_state(),
                            clients: imported.keeper_clients(),
                        },
                        None,
                    )?;
                } else {
                    self.queue_error("unknown import generation")?;
                }
            }
            KeeperRequest::Ping => {
                self.queue_response(&KeeperResponse::Pong, None)?;
            }
        }
        Ok(())
    }
}

#[cfg(target_os = "linux")]
fn set_socket_timeouts(stream: &UnixStream, timeout: Duration) {
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
}

#[cfg(target_os = "linux")]
impl Drop for UnixKeeperDaemon {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.socket_path);
    }
}

#[cfg(not(target_os = "linux"))]
pub struct UnixKeeperDaemon;

#[cfg(not(target_os = "linux"))]
impl UnixKeeperDaemon {
    pub fn bind(_keeper: Arc<WeightKeeper>, _socket_path: impl Into<PathBuf>) -> Result<Self> {
        bail!("Unix weight keeper daemon is unsupported on this platform")
    }

    pub fn run(self) -> Result<()> {
        bail!("Unix weight keeper daemon is unsupported on this platform")
    }
}

#[cfg(target_os = "linux")]
const MAX_CONNECTION_IMPORTS: usize = 64;

pub struct UnixKeeperClient {
    socket_path: PathBuf,
}

impl UnixKeeperClient {
    pub fn connect(socket_path: impl Into<PathBuf>) -> Result<Self> {
        let client = Self {
            socket_path: socket_path.into(),
        };
        client.ping()?;
        Ok(client)
    }

    #[cfg(target_os = "linux")]
    fn connect_stream(&self) -> Result<UnixStream> {
        let stream = UnixStream::connect(&self.socket_path).with_context(|| {
            format!(
                "failed to connect to weight keeper {}",
                self.socket_path.display()
            )
        })?;
        set_socket_timeouts(&stream, Duration::from_secs(30));
        Ok(stream)
    }

    #[cfg(target_os = "linux")]
    fn ping(&self) -> Result<()> {
        let mut stream = self.connect_stream()?;
        send_message(&mut stream, &KeeperRequest::Ping, None)?;
        match read_message(&mut stream)?.context("weight keeper closed during ping")? {
            (bytes, None) => match serde_json::from_slice(&bytes)? {
                KeeperResponse::Pong => Ok(()),
                KeeperResponse::Error { message } => bail!(message),
                _ => bail!("unexpected weight keeper ping response"),
            },
            (_, Some(_)) => bail!("unexpected FD in weight keeper ping response"),
        }
    }

    #[cfg(not(target_os = "linux"))]
    fn ping(&self) -> Result<()> {
        bail!(
            "Unix weight keeper client {} is unsupported on this platform",
            self.socket_path.display()
        )
    }

    #[cfg(target_os = "linux")]
    fn import_remote(&self, manifest: &WeightKeeperManifest) -> Result<WeightImport> {
        let started = Instant::now();
        let mut stream = self.connect_stream()?;
        send_message(
            &mut stream,
            &KeeperRequest::Import {
                manifest: manifest.clone(),
            },
            None,
        )?;
        let (bytes, fd) =
            read_message(&mut stream)?.context("weight keeper closed during import")?;
        match serde_json::from_slice(&bytes).context("invalid weight keeper response")? {
            KeeperResponse::Imported {
                manifest: imported_manifest,
                generation,
                handle,
            } => {
                ensure!(
                    &imported_manifest == manifest,
                    "weight keeper returned a different manifest"
                );
                let handle = match (handle, fd) {
                    (WireHandle::Token(token), None) => AllocationHandle::Token(token),
                    (WireHandle::Fd, Some(fd)) => AllocationHandle::Fd(fd),
                    (WireHandle::Token(_), Some(_)) => {
                        bail!("token response unexpectedly included an FD")
                    }
                    (WireHandle::Fd, None) => bail!("FD response did not include an FD"),
                };
                Ok(WeightImport {
                    manifest: imported_manifest,
                    generation,
                    handle,
                    import_latency: started.elapsed(),
                    lease: Box::new(RemoteLease {
                        stream: Mutex::new(stream),
                        rank: manifest.rank,
                        generation,
                    }),
                })
            }
            KeeperResponse::Error { message } => bail!(message),
            _ => bail!("unexpected weight keeper import response"),
        }
    }

    #[cfg(not(target_os = "linux"))]
    fn import_remote(&self, _manifest: &WeightKeeperManifest) -> Result<WeightImport> {
        bail!(
            "Unix weight keeper client {} is unsupported on this platform",
            self.socket_path.display()
        )
    }
}

impl WeightKeeperClient for UnixKeeperClient {
    fn import(&self, manifest: &WeightKeeperManifest) -> Result<WeightImport> {
        self.import_remote(manifest)
    }
}

#[cfg(target_os = "linux")]
struct RemoteLease {
    stream: Mutex<UnixStream>,
    rank: u32,
    generation: u64,
}

#[cfg(target_os = "linux")]
impl RemoteLease {
    fn status(&self) -> Result<(KeeperState, usize)> {
        let mut stream = lock(&self.stream);
        send_message(
            &mut stream,
            &KeeperRequest::Status {
                rank: self.rank,
                generation: self.generation,
            },
            None,
        )?;
        let (bytes, fd) =
            read_message(&mut stream)?.context("weight keeper closed during status")?;
        ensure!(
            fd.is_none(),
            "unexpected FD in weight keeper status response"
        );
        match serde_json::from_slice(&bytes)? {
            KeeperResponse::Status { state, clients } => Ok((state, clients)),
            KeeperResponse::Error { message } => bail!(message),
            _ => bail!("unexpected weight keeper status response"),
        }
    }

    fn status_or_retired(&self) -> (KeeperState, usize) {
        self.status().unwrap_or((KeeperState::Retired, 0))
    }
}

#[cfg(target_os = "linux")]
impl Lease for RemoteLease {
    fn state(&self) -> KeeperState {
        self.status_or_retired().0
    }

    fn clients(&self) -> usize {
        self.status_or_retired().1
    }
}

#[cfg(target_os = "linux")]
impl Drop for RemoteLease {
    fn drop(&mut self) {
        let mut stream = lock(&self.stream);
        if release_remote(&mut stream, self.rank, self.generation).is_err() {
            let _ = stream.shutdown(std::net::Shutdown::Both);
        }
    }
}

#[cfg(target_os = "linux")]
fn release_remote(stream: &mut UnixStream, rank: u32, generation: u64) -> Result<()> {
    send_message(stream, &KeeperRequest::Release { rank, generation }, None)?;
    let (bytes, fd) = read_message(stream)?.context("weight keeper closed during release")?;
    ensure!(
        fd.is_none(),
        "unexpected FD in weight keeper release response"
    );
    match serde_json::from_slice(&bytes)? {
        KeeperResponse::Released => Ok(()),
        KeeperResponse::Error { message } => bail!(message),
        _ => bail!("unexpected weight keeper release response"),
    }
}

#[cfg(target_os = "linux")]
fn send_error(stream: &mut UnixStream, message: &str) -> Result<()> {
    send_message(
        stream,
        &KeeperResponse::Error {
            message: message.to_owned(),
        },
        None,
    )
}

#[cfg(target_os = "linux")]
const MAX_MESSAGE_BYTES: usize = 64 * 1024;

#[cfg(target_os = "linux")]
fn drain_scm_rights(header: &libc::msghdr, out: &mut Vec<OwnedFd>) -> Result<()> {
    unsafe {
        let mut cmsg = libc::CMSG_FIRSTHDR(header);
        while !cmsg.is_null() {
            if (*cmsg).cmsg_level == libc::SOL_SOCKET && (*cmsg).cmsg_type == libc::SCM_RIGHTS {
                let header_len = libc::CMSG_LEN(0) as usize;
                ensure!(
                    (*cmsg).cmsg_len as usize >= header_len,
                    "invalid SCM_RIGHTS header"
                );
                let data_len = (*cmsg).cmsg_len as usize - header_len;
                ensure!(
                    data_len.is_multiple_of(size_of::<libc::c_int>()),
                    "invalid SCM_RIGHTS data length"
                );
                let data = libc::CMSG_DATA(cmsg).cast::<libc::c_int>();
                for index in 0..data_len / size_of::<libc::c_int>() {
                    let raw_fd = data.add(index).read_unaligned();
                    out.push(OwnedFd::from_raw_fd(raw_fd));
                }
            }
            cmsg = libc::CMSG_NXTHDR(header, cmsg);
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn send_message<T: Serialize>(
    stream: &mut UnixStream,
    message: &T,
    fd: Option<&OwnedFd>,
) -> Result<()> {
    let mut bytes = serde_json::to_vec(message)?;
    ensure!(
        bytes.len() < MAX_MESSAGE_BYTES,
        "weight keeper message exceeds {} bytes",
        MAX_MESSAGE_BYTES
    );
    bytes.push(b'\n');
    let Some(fd) = fd else {
        stream.write_all(&bytes)?;
        return Ok(());
    };

    let mut byte = bytes[0];
    let mut iov = libc::iovec {
        iov_base: (&mut byte as *mut u8).cast(),
        iov_len: 1,
    };
    let mut control = [0usize; 8];
    let mut header: libc::msghdr = unsafe { std::mem::zeroed() };
    header.msg_iov = &mut iov;
    header.msg_iovlen = 1;
    header.msg_control = control.as_mut_ptr().cast();
    header.msg_controllen = unsafe { libc::CMSG_SPACE(size_of::<libc::c_int>() as u32) } as usize;
    unsafe {
        let cmsg = libc::CMSG_FIRSTHDR(&header);
        ensure!(!cmsg.is_null(), "failed to allocate SCM_RIGHTS header");
        (*cmsg).cmsg_level = libc::SOL_SOCKET;
        (*cmsg).cmsg_type = libc::SCM_RIGHTS;
        (*cmsg).cmsg_len = libc::CMSG_LEN(size_of::<libc::c_int>() as u32) as _;
        libc::CMSG_DATA(cmsg)
            .cast::<libc::c_int>()
            .write(fd.as_raw_fd());
    }
    let sent = loop {
        let result = unsafe { libc::sendmsg(stream.as_raw_fd(), &header, libc::MSG_NOSIGNAL) };
        if result < 0 {
            let error = std::io::Error::last_os_error();
            if error.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(error).context("SCM_RIGHTS send failed");
        }
        break result;
    };
    ensure!(sent == 1, "partial SCM_RIGHTS header send");
    stream.write_all(&bytes[1..])?;
    Ok(())
}

#[cfg(target_os = "linux")]
fn read_message(stream: &mut UnixStream) -> Result<Option<(Vec<u8>, Option<OwnedFd>)>> {
    let mut bytes = Vec::new();
    let mut received_fds = Vec::new();
    loop {
        let remaining = MAX_MESSAGE_BYTES
            .checked_sub(bytes.len())
            .context("weight keeper message length overflow")?;
        ensure!(
            remaining > 0,
            "weight keeper message exceeds {} bytes",
            MAX_MESSAGE_BYTES
        );
        let chunk_len = remaining.min(4096);
        let mut chunk = [0u8; 4096];
        let mut iov = libc::iovec {
            iov_base: chunk.as_mut_ptr().cast(),
            iov_len: chunk_len,
        };
        let mut control = [0usize; 8];
        let mut header: libc::msghdr = unsafe { std::mem::zeroed() };
        header.msg_iov = &mut iov;
        header.msg_iovlen = 1;
        header.msg_control = control.as_mut_ptr().cast();
        header.msg_controllen = size_of_val(&control);
        let received = unsafe { libc::recvmsg(stream.as_raw_fd(), &mut header, 0) };
        if received < 0 {
            let error = std::io::Error::last_os_error();
            if error.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(error).context("weight keeper receive failed");
        }
        let received = usize::try_from(received)?;
        drain_scm_rights(&header, &mut received_fds)?;
        ensure!(received <= chunk_len, "weight keeper receive overflow");
        ensure!(
            header.msg_flags & (libc::MSG_CTRUNC | libc::MSG_TRUNC) == 0,
            "truncated weight keeper message or ancillary data"
        );
        if received == 0 {
            if bytes.is_empty() {
                return Ok(None);
            }
            bail!("weight keeper closed in the middle of a message");
        }
        bytes.extend_from_slice(&chunk[..received]);
        if bytes.contains(&b'\n') {
            ensure!(
                bytes.last() == Some(&b'\n'),
                "pipelined weight keeper messages are not supported"
            );
            ensure!(
                received_fds.len() <= 1,
                "multiple FDs in one weight keeper message"
            );
            return Ok(Some((bytes, received_fds.pop())));
        }
    }
}
