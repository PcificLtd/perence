//! Architecture F: VMM POSIX FD Weight-Keeper Daemon & Client (`SCM_RIGHTS` over Unix socket).
//!
//! Keeps the 22 GB `.q4bin` model weights resident in a 2 MiB VMM `DEVICE` allocation
//! (`CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR`, 248.1 GB/s GPU read on GB10) across server
//! restarts. When a new `qwen4_live_server` boots with `QWEN4_WEIGHT_KEEPER_SOCK` set, it
//! receives the exported POSIX file descriptor over a local Unix domain socket in <1 ms and
//! maps the weights directly into its GPU VA space via `cuMemImportFromShareableHandle` — cutting
//! warm restart time by 12x+ (`3.12 s -> <0.25 s`) with zero NVMe I/O.

use std::io::{IoSlice, IoSliceMut, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::net::UnixStream;

use anyhow::{Context, bail};
use serde::{Deserialize, Serialize};

/// Default Unix domain socket path for the local VMM weight-keeper daemon.
pub const DEFAULT_WEIGHT_KEEPER_SOCK: &str = "/tmp/perence-weight-keeper.sock";

/// Environment variable naming the Unix domain socket of a running `qwen4_weight_keeper` daemon.
pub const WEIGHT_KEEPER_SOCK_ENV: &str = "QWEN4_WEIGHT_KEEPER_SOCK";

/// Wire manifest describing an exported VMM `.q4bin` weight buffer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightKeeperManifest {
    pub cache_path: String,
    pub checksum_fnv1a64: u64,
    pub logical_bytes: usize,
    pub mapped_bytes: usize,
    pub tensor_count: usize,
}

/// Sends `payload` together with a single POSIX file descriptor `fd` over `stream` using
/// `sendmsg(2)` + `SCM_RIGHTS`.
pub fn send_fd_with_payload(stream: &UnixStream, fd: i32, payload: &[u8]) -> anyhow::Result<()> {
    if payload.is_empty() {
        bail!("SCM_RIGHTS send requires at least 1 payload byte");
    }
    if fd < 0 {
        bail!("invalid file descriptor {fd}");
    }
    let len_prefix = (payload.len() as u32).to_le_bytes();
    let iov = [IoSlice::new(&len_prefix)];
    // SAFETY: `CMSG_SPACE` computes the aligned control buffer size for one `c_int` FD.
    let cmsg_space = unsafe { libc::CMSG_SPACE(std::mem::size_of::<libc::c_int>() as u32) } as usize;
    let mut cmsg_buf = vec![0u8; cmsg_space];

    // SAFETY: Zeroed `msghdr` is valid before setting iov/control fields.
    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    msg.msg_iov = iov.as_ptr() as *mut libc::iovec;
    msg.msg_iovlen = 1;
    msg.msg_control = cmsg_buf.as_mut_ptr().cast();
    msg.msg_controllen = cmsg_space as _;

    // SAFETY: `cmsg_buf` has exact `CMSG_SPACE(sizeof(c_int))` bytes and `msg` points to it.
    unsafe {
        let cmsg = libc::CMSG_FIRSTHDR(&msg);
        if cmsg.is_null() {
            bail!("CMSG_FIRSTHDR returned null");
        }
        (*cmsg).cmsg_level = libc::SOL_SOCKET;
        (*cmsg).cmsg_type = libc::SCM_RIGHTS;
        (*cmsg).cmsg_len = libc::CMSG_LEN(std::mem::size_of::<libc::c_int>() as u32) as _;
        let fd_val: libc::c_int = fd;
        std::ptr::copy_nonoverlapping(
            std::ptr::addr_of!(fd_val).cast::<u8>(),
            libc::CMSG_DATA(cmsg),
            std::mem::size_of::<libc::c_int>(),
        );
    }

    // SAFETY: `stream.as_raw_fd()` is a valid connected Unix socket and `msg` references live memory.
    let sent = unsafe { libc::sendmsg(stream.as_raw_fd(), &msg, 0) };
    if sent < 0 {
        return Err(std::io::Error::last_os_error()).context("sendmsg(SCM_RIGHTS) failed");
    }
    if sent as usize != len_prefix.len() {
        bail!(
            "short sendmsg(SCM_RIGHTS) write: sent {sent} of {} bytes",
            len_prefix.len()
        );
    }
    let mut sock = stream;
    sock.write_all(payload)
        .context("write SCM_RIGHTS manifest payload")?;
    Ok(())
}

/// Receives a single POSIX file descriptor and its accompanying payload sent by
/// [`send_fd_with_payload`]. Caller owns the returned FD and must close it when finished.
pub fn recv_fd_with_payload(stream: &UnixStream) -> anyhow::Result<(i32, Vec<u8>)> {
    let mut len_prefix = [0u8; 4];
    let mut iov = [IoSliceMut::new(&mut len_prefix)];
    // SAFETY: `CMSG_SPACE` computes aligned control buffer size for one `c_int` FD.
    let cmsg_space = unsafe { libc::CMSG_SPACE(std::mem::size_of::<libc::c_int>() as u32) } as usize;
    let mut cmsg_buf = vec![0u8; cmsg_space];

    // SAFETY: Zeroed `msghdr` is valid before setting iov/control fields.
    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    msg.msg_iov = iov.as_mut_ptr().cast();
    msg.msg_iovlen = 1;
    msg.msg_control = cmsg_buf.as_mut_ptr().cast();
    msg.msg_controllen = cmsg_space as _;

    // SAFETY: `stream.as_raw_fd()` is a valid connected Unix socket and `msg` references live memory.
    let recvd = unsafe { libc::recvmsg(stream.as_raw_fd(), &mut msg, 0) };
    if recvd < 0 {
        return Err(std::io::Error::last_os_error()).context("recvmsg(SCM_RIGHTS) failed");
    }
    if recvd as usize != len_prefix.len() {
        bail!(
            "short recvmsg(SCM_RIGHTS) read: got {recvd} of {} bytes",
            len_prefix.len()
        );
    }

    let mut received_fd: Option<i32> = None;
    // SAFETY: Iterates control messages returned by the kernel in `cmsg_buf`.
    unsafe {
        let mut cmsg = libc::CMSG_FIRSTHDR(&msg);
        while !cmsg.is_null() {
            if (*cmsg).cmsg_level == libc::SOL_SOCKET && (*cmsg).cmsg_type == libc::SCM_RIGHTS {
                let mut fd_val: libc::c_int = -1;
                std::ptr::copy_nonoverlapping(
                    libc::CMSG_DATA(cmsg),
                    std::ptr::addr_of_mut!(fd_val).cast::<u8>(),
                    std::mem::size_of::<libc::c_int>(),
                );
                received_fd = Some(fd_val);
                break;
            }
            cmsg = libc::CMSG_NXTHDR(&msg, cmsg);
        }
    }
    let fd = received_fd.ok_or_else(|| anyhow::anyhow!("missing SCM_RIGHTS file descriptor"))?;
    let payload_len = u32::from_le_bytes(len_prefix) as usize;
    if payload_len > 64 * 1024 * 1024 {
        // SAFETY: Close leaked FD on malformed framing.
        unsafe {
            let _ = libc::close(fd);
        }
        bail!("SCM_RIGHTS payload length {payload_len} exceeds 64 MiB safety limit");
    }
    let mut payload = vec![0u8; payload_len];
    let mut sock = stream;
    if let Err(err) = sock.read_exact(&mut payload) {
        // SAFETY: Close FD if payload read fails.
        unsafe {
            let _ = libc::close(fd);
        }
        return Err(err).context("read SCM_RIGHTS manifest payload");
    }
    Ok((fd, payload))
}

/// Checks whether a weight-keeper manifest matches the `.q4bin` image header a server wants to boot.
pub fn manifest_matches_header(
    manifest: &WeightKeeperManifest,
    expected_checksum: u64,
    expected_data_len: usize,
    expected_tensor_count: usize,
) -> bool {
    manifest.checksum_fnv1a64 == expected_checksum
        && manifest.logical_bytes == expected_data_len
        && manifest.tensor_count == expected_tensor_count
}

/// Resolves the weight-keeper socket path from `QWEN4_WEIGHT_KEEPER_SOCK` when set and non-empty.
pub fn weight_keeper_sock_from_env() -> Option<std::path::PathBuf> {
    std::env::var(WEIGHT_KEEPER_SOCK_ENV)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(std::path::PathBuf::from)
}

#[cfg(feature = "cuda")]
pub mod cuda_keeper {
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::Path;
    use std::time::Instant;

    use anyhow::{Context, bail};
    use qwen4_kernels::ComputeBackend;
    use qwen4_kernels::backend::{CudaBackend, VmmDeviceBuffer};
    use qwen4_weights::{
        FlatImageHeader, FlatLoadMode, FlatStreamOptions, read_flat_image_header,
        stream_flat_payload_pipelined,
    };
    use tracing::{info, warn};

    use super::{
        WeightKeeperManifest, manifest_matches_header, recv_fd_with_payload, send_fd_with_payload,
    };

    /// Runs the persistent VMM POSIX FD weight-keeper daemon: loads `cache_path` (`.q4bin`) once
    /// into a 2 MiB `VmmDeviceBuffer` (`posix_exportable = true`), exports its POSIX FD, and
    /// hands it to every connecting `qwen4_live_server` over `sock_path` via `SCM_RIGHTS`.
    pub fn run_weight_keeper_daemon(cache_path: &Path, sock_path: &Path) -> anyhow::Result<()> {
        let t0 = Instant::now();
        let backend = CudaBackend::new(0).context("init CudaBackend in weight keeper")?;
        let props = backend.device_properties();
        if !props.vmm_supported || !props.posix_fd_export_supported {
            bail!(
                "device {} lacks CUDA VMM POSIX FD export (vmm={}, posix_fd={})",
                props.name,
                props.vmm_supported,
                props.posix_fd_export_supported
            );
        }

        let header = read_flat_image_header(cache_path)
            .with_context(|| format!("read .q4bin header {}", cache_path.display()))?;
        let data_len = header.data_len as usize;
        let vmm_buf = backend
            .alloc_vmm_device_bytes(data_len, true)
            .with_context(|| format!("allocate {data_len} B POSIX-exportable VMM device buffer"))?;

        let stream_opts = FlatStreamOptions::for_mode(FlatLoadMode::Auto, false)
            .resolve_for_path(cache_path);
        let dev_ptr = vmm_buf.device_ptr();
        let dma_stream = backend.create_nonblocking_stream()?;
        let stats = stream_flat_payload_pipelined(
            cache_path,
            &header,
            stream_opts,
            |chunk_bytes| {
                backend
                    .alloc_pinned_host_bytes(chunk_bytes)
                    .map_err(|e| qwen4_weights::WeightsError::InvalidFlatImage(e.to_string()))
            },
            |off, slice| {
                // SAFETY: `dev_ptr + off` is within `vmm_buf` and `slice` is pinned host memory.
                unsafe {
                    backend
                        .copy_htod_async_on_stream(dev_ptr + off as u64, slice, dma_stream.raw())
                        .map_err(|e| qwen4_weights::WeightsError::InvalidFlatImage(e.to_string()))?;
                }
                dma_stream
                    .synchronize()
                    .map_err(|e| qwen4_weights::WeightsError::InvalidFlatImage(e.to_string()))
            },
        )
        .context("stream .q4bin into VMM weight-keeper buffer")?;

        let exported_fd = vmm_buf
            .export_posix_fd()
            .context("export VmmDeviceBuffer POSIX FD")?;

        let manifest = WeightKeeperManifest {
            cache_path: cache_path.display().to_string(),
            checksum_fnv1a64: header.checksum_fnv1a64,
            logical_bytes: vmm_buf.bytes(),
            mapped_bytes: vmm_buf.mapped_bytes(),
            tensor_count: header.tensors.len(),
        };
        let manifest_bytes = serde_json::to_vec(&manifest).context("serialize weight manifest")?;

        if sock_path.exists() {
            let _ = std::fs::remove_file(sock_path);
        }
        let listener = UnixListener::bind(sock_path)
            .with_context(|| format!("bind weight keeper socket {}", sock_path.display()))?;
        info!(
            socket = %sock_path.display(),
            gb = format_args!("{:.2}", data_len as f64 / 1e9),
            gb_s = format_args!("{:.2}", stats.gb_per_sec),
            boot_ms = format_args!("{:.1}", t0.elapsed().as_secs_f64() * 1000.0),
            "qwen4_weight_keeper ready (serving VMM POSIX FD over SCM_RIGHTS)"
        );

        for incoming in listener.incoming() {
            match incoming {
                Ok(stream) => {
                    if let Err(err) = send_fd_with_payload(&stream, exported_fd, &manifest_bytes) {
                        warn!(error = %err, "weight keeper failed to hand off POSIX FD");
                    }
                }
                Err(err) => {
                    warn!(error = %err, "weight keeper accept error");
                }
            }
        }
        // SAFETY: Close exported FD if accept loop ever terminates.
        unsafe {
            let _ = libc::close(exported_fd);
        }
        Ok(())
    }

    /// Attempts to import the `.q4bin` GPU weights from a running `qwen4_weight_keeper` daemon in
    /// <1 ms. Returns `Ok(None)` cleanly if the socket is unavailable or holds a different `.q4bin`
    /// image so the caller seamlessly falls back to cold NVMe loading.
    pub fn try_import_from_weight_keeper(
        backend: &CudaBackend,
        sock_path: &Path,
        expected_header: &FlatImageHeader,
    ) -> anyhow::Result<Option<VmmDeviceBuffer>> {
        let props = backend.device_properties();
        if !props.vmm_supported || !props.posix_fd_export_supported {
            return Ok(None);
        }
        let Ok(stream) = UnixStream::connect(sock_path) else {
            return Ok(None);
        };
        let (fd, payload) = recv_fd_with_payload(&stream)?;
        let manifest: WeightKeeperManifest = match serde_json::from_slice(&payload) {
            Ok(m) => m,
            Err(err) => {
                // SAFETY: Always close received FD on parse failure.
                unsafe {
                    let _ = libc::close(fd);
                }
                return Err(err).context("parse weight keeper manifest");
            }
        };
        if !manifest_matches_header(
            &manifest,
            expected_header.checksum_fnv1a64,
            expected_header.data_len as usize,
            expected_header.tensors.len(),
        ) {
            // SAFETY: Close mismatched FD before falling back to NVMe load.
            unsafe {
                let _ = libc::close(fd);
            }
            warn!(
                keeper_cache = %manifest.cache_path,
                "weight keeper holds a different .q4bin image; falling back to disk load"
            );
            return Ok(None);
        }
        let imported = backend.import_vmm_device_from_posix_fd(
            fd,
            manifest.logical_bytes,
            manifest.mapped_bytes,
        );
        // SAFETY: CUDA retains its own reference to the underlying VMM allocation after import.
        unsafe {
            let _ = libc::close(fd);
        }
        Ok(Some(imported?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Seek, SeekFrom};
    use std::os::unix::net::UnixListener;

    #[test]
    fn scm_rights_passes_real_posix_fd_and_manifest_over_unix_socket() {
        let sock_path = std::env::temp_dir().join(format!(
            "perence_wk_test_{}_{}.sock",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_file(&sock_path);
        let listener = UnixListener::bind(&sock_path).unwrap();

        let tmp_file_path = std::env::temp_dir().join(format!(
            "perence_wk_payload_{}.bin",
            std::process::id()
        ));
        std::fs::write(&tmp_file_path, b"perence-vmm-weight-keeper-ok").unwrap();
        let file = std::fs::File::open(&tmp_file_path).unwrap();

        let manifest = WeightKeeperManifest {
            cache_path: "/models/qwen4.q4bin".to_string(),
            checksum_fnv1a64: 0xdead_beef_cafe_babe,
            logical_bytes: 22_000_000_000,
            mapped_bytes: 22_001_221_632,
            tensor_count: 1024,
        };
        assert!(manifest_matches_header(
            &manifest,
            0xdead_beef_cafe_babe,
            22_000_000_000,
            1024
        ));
        assert!(!manifest_matches_header(&manifest, 0x1234, 22_000_000_000, 1024));

        let payload = serde_json::to_vec(&manifest).unwrap();
        let send_fd = file.as_raw_fd();
        let sock_clone = sock_path.clone();

        let server = std::thread::spawn(move || {
            let (conn, _) = listener.accept().unwrap();
            send_fd_with_payload(&conn, send_fd, &payload).unwrap();
        });

        let client = UnixStream::connect(&sock_clone).unwrap();
        let (rx_fd, rx_payload) = recv_fd_with_payload(&client).unwrap();
        server.join().unwrap();

        let rx_manifest: WeightKeeperManifest = serde_json::from_slice(&rx_payload).unwrap();
        assert_eq!(rx_manifest, manifest);
        assert!(rx_fd >= 0);

        // Read through the transferred POSIX FD to prove kernel FD handoff worked.
        // SAFETY: `rx_fd` is a valid owned file descriptor received via `SCM_RIGHTS`.
        let mut rx_file = unsafe {
            use std::os::fd::FromRawFd;
            std::fs::File::from_raw_fd(rx_fd)
        };
        rx_file.seek(SeekFrom::Start(0)).unwrap();
        let mut content = String::new();
        rx_file.read_to_string(&mut content).unwrap();
        assert_eq!(content, "perence-vmm-weight-keeper-ok");

        let _ = std::fs::remove_file(&sock_path);
        let _ = std::fs::remove_file(&tmp_file_path);
    }
}
