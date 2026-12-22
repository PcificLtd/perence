use std::{
    io::{Read, Write},
    os::fd::OwnedFd,
    os::unix::net::UnixStream,
    os::unix::process::CommandExt,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        Mutex, MutexGuard,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use anyhow::{Context, Result, bail, ensure};
use zeroize::Zeroizing;

use crate::model_config::{MAX_POS, VOCAB};

const PROGRAM: &str = include_str!("../../scripts/official_tekken.py");

#[derive(Debug)]
struct Worker {
    child: Child,
    socket: UnixStream,
    private: bool,
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.socket.shutdown(std::net::Shutdown::Both);
        if let Ok(pid) = i32::try_from(self.child.id()) {
            unsafe { libc::killpg(pid, libc::SIGKILL) };
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Worker {
    fn start(path: &Path, private: bool) -> Result<Self> {
        let (socket, remote) = UnixStream::pair()?;
        let timeout = Some(Duration::from_secs(120));
        socket.set_read_timeout(timeout)?;
        socket.set_write_timeout(timeout)?;
        let exe = std::env::var_os("PERENCE_MISTRAL_PYTHON").unwrap_or_else(|| "python3".into());
        let mut command = Command::new(exe);
        command.args(["-I", "-B", "-c", PROGRAM]).arg(path);
        if private {
            command.arg("--private");
        }
        let child = command
            .process_group(0)
            .env_clear()
            .env("OMP_NUM_THREADS", "1")
            .env("OPENBLAS_NUM_THREADS", "1")
            .stdin(Stdio::from(OwnedFd::from(remote.try_clone()?)))
            .stdout(Stdio::from(OwnedFd::from(remote)))
            .stderr(Stdio::null())
            .spawn()
            .context("start official Mistral tokenizer, check PERENCE_MISTRAL_PYTHON")?;
        drop(command);
        let mut worker = Self {
            child,
            socket,
            private,
        };
        let mut ready = [0u8; 8];
        worker.socket.read_exact(&mut ready).context(
            "Mistral tokenizer startup failed, check tekken.json and the mistral-common[image] installation in PERENCE_MISTRAL_PYTHON",
        )?;
        ensure!(&ready == b"MISTV015", "unexpected tokenizer protocol");
        Ok(worker)
    }

    fn encode(&mut self, body: &[u8]) -> Result<Option<Vec<u32>>> {
        self.socket
            .write_all(&u32::try_from(body.len())?.to_le_bytes())?;
        self.socket.write_all(body)?;
        read_response(&mut self.socket, self.private)
    }
}

fn read_response(socket: &mut impl Read, private: bool) -> Result<Option<Vec<u32>>> {
    let mut count = [0u8; 4];
    socket.read_exact(&mut count)?;
    let count = u32::from_le_bytes(count) as usize;
    ensure!(count <= MAX_POS, "invalid tokenizer frame length");
    let mut tokens = Zeroizing::new(vec![0u32; count]);
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(tokens.as_mut_ptr().cast::<u8>(), count * size_of::<u32>())
    };
    socket.read_exact(bytes)?;
    if private {
        let mut marker = [0u8; 1];
        socket.read_exact(&mut marker)?;
        ensure!(marker == *b"R", "private tokenizer child was not reaped");
    }
    if count == 0 {
        return Ok(None);
    }
    for id in tokens.iter_mut() {
        *id = u32::from_le(*id);
        ensure!((*id as usize) < VOCAB, "token outside model vocabulary");
    }
    Ok(Some(std::mem::take(&mut *tokens)))
}

#[derive(Debug)]
pub(super) struct Official {
    path: PathBuf,
    separate_large: AtomicBool,
    workers: [Mutex<Option<Worker>>; 4],
    gates: [std::sync::Arc<tokio::sync::Semaphore>; 4],
}

impl Official {
    pub(super) fn new(path: &Path) -> Self {
        Self {
            path: path.into(),
            separate_large: AtomicBool::new(false),
            workers: std::array::from_fn(|_| Mutex::default()),
            gates: std::array::from_fn(|_| std::sync::Arc::new(tokio::sync::Semaphore::new(1))),
        }
    }

    fn configure(&self, cpus: usize, available: u64) {
        self.separate_large
            .store(cpus >= 4 && available >= 8 << 30, Ordering::Release);
    }

    fn lane(&self, body: &serde_json::Value, private: bool) -> usize {
        fn remaining(value: &serde_json::Value, budget: usize) -> Option<usize> {
            use serde_json::Value;
            match value {
                Value::String(text) => budget.checked_sub(text.len()),
                Value::Array(parts) => parts.iter().try_fold(budget, |n, v| remaining(v, n)),
                Value::Object(fields) => fields.values().try_fold(budget, |n, v| remaining(v, n)),
                _ => Some(budget),
            }
        }
        let large =
            self.separate_large.load(Ordering::Acquire) && remaining(body, 64 << 10).is_none();
        usize::from(private) + 2 * usize::from(large)
    }

    pub(super) async fn permit(
        &self,
        body: &serde_json::Value,
        private: bool,
    ) -> Result<tokio::sync::OwnedSemaphorePermit> {
        Ok(self.gates[self.lane(body, private)]
            .clone()
            .acquire_owned()
            .await?)
    }

    fn ready(&self, lane: usize) -> Result<MutexGuard<'_, Option<Worker>>> {
        let mut slot = self.workers[lane]
            .lock()
            .map_err(|_| anyhow::anyhow!("tokenizer lock poisoned"))?;
        if slot.is_none() {
            *slot = Some(Worker::start(&self.path, !lane.is_multiple_of(2))?);
        }
        Ok(slot)
    }

    pub(super) fn warm(&self, private: bool, cpus: usize, available: u64) -> Result<()> {
        self.configure(cpus, available);
        let lane = usize::from(private);
        std::thread::scope(|scope| {
            let extra = self
                .separate_large
                .load(Ordering::Acquire)
                .then(|| scope.spawn(|| self.ready(lane + 2).map(drop)));
            drop(self.ready(lane)?);
            if let Some(extra) = extra {
                extra
                    .join()
                    .map_err(|_| anyhow::anyhow!("large request tokenizer worker failed"))??;
            }
            Ok(())
        })
    }

    pub(super) fn encode(
        &self,
        frame: &[u8],
        body: &serde_json::Value,
        private: bool,
    ) -> Result<Vec<u32>> {
        ensure!(frame.len() <= 64 << 20, "tokenizer input too large");
        let mut slot = self.ready(self.lane(body, private))?;
        match slot
            .as_mut()
            .context("tokenizer unavailable")?
            .encode(frame)
        {
            Ok(Some(tokens)) => Ok(tokens),
            Ok(None) => bail!("official Mistral tokenizer rejected input or context length"),
            Err(error) => {
                *slot = None;
                Err(error.context("official Mistral tokenizer unavailable"))
            }
        }
    }
}

#[cfg(test)]
mod admission {
    use super::*;
    use serde_json::json;

    #[test]
    fn startup_errors_do_not_require_a_different_tokenizer_release() {
        let dir = tempfile::tempdir().unwrap();
        let err = Worker::start(&dir.path().join("missing.json"), false).unwrap_err();
        let message = err.to_string();
        if let Some(e) = err.downcast_ref::<std::io::Error>() {
            use std::io::ErrorKind;
            assert!(!matches!(
                e.kind(),
                ErrorKind::TimedOut | ErrorKind::WouldBlock
            ));
        }
        assert!(message.contains("PERENCE_MISTRAL_PYTHON"), "{message}");
        assert!(!message.contains("=="), "{message}");
    }

    #[test]
    fn direct_token_frames_reuse_the_receive_buffer_and_reject_partial_or_invalid_words() {
        struct Frame<'a> {
            payload: &'a [u8],
            address: usize,
        }
        impl Read for Frame<'_> {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                if buf.len() > 4 {
                    self.address = buf.as_ptr().addr();
                }
                self.payload.read(buf)
            }
        }

        let mut frame = Frame {
            payload: &[3, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 255, 255, 3, 0, b'R'],
            address: 0,
        };
        let ids = read_response(&mut frame, true).unwrap().unwrap();
        assert_eq!(ids, [1, 256, 262143]);
        assert_eq!(frame.address, ids.as_ptr().addr());
        for mut payload in [
            &[1, 0, 0, 0, 0, 0, 4, 0][..],
            &[2, 0, 0, 0, 1, 0, 0, 0, 42, 0][..],
            &[1, 0, 16, 0][..],
        ] {
            assert!(read_response(&mut payload, false).is_err());
        }
    }

    #[test]
    fn missing_or_invalid_private_retirement_prevents_both_success_and_reuse() {
        for tokens in [vec![0u32], vec![1u32, 42]] {
            for marker in [vec![], vec![b'X'], vec![b'R']] {
                let (mut socket, mut peer) = UnixStream::pair().unwrap();
                for word in &tokens {
                    peer.write_all(&word.to_le_bytes()).unwrap();
                }
                peer.write_all(&marker).unwrap();
                peer.shutdown(std::net::Shutdown::Write).unwrap();
                let result = read_response(&mut socket, true);
                if marker == b"R" {
                    assert_eq!(result.unwrap(), (tokens[0] > 0).then(|| vec![42]));
                } else {
                    assert!(result.is_err());
                }
            }
        }
    }

    #[test]
    fn conservative_hosts_still_separate_private_data() {
        for (cpus, bytes) in [(1, 1 << 36), (4, 1 << 31), (16, 0)] {
            let worker = Official::new(Path::new("unused"));
            worker.configure(cpus, bytes);
            let long = json!({"prompt":"a".repeat(200_000)});
            let short = json!({"prompt":"a"});
            for private in [false, true] {
                assert_eq!(worker.lane(&short, private), worker.lane(&long, private));
            }
            assert_ne!(worker.lane(&short, false), worker.lane(&long, true));
        }
    }

    #[tokio::test]
    async fn long_requests_do_not_own_the_short_prompt_or_private_queue() -> Result<()> {
        let worker = Official::new(Path::new("unused"));
        worker.configure(8, 16 << 30);
        let short = json!({"messages":[{"role":"user","content":"Please explain the error."}]});
        let long = json!({"prompt":"ç".repeat(64 << 10)});
        let long_lane = worker.lane(&long, false);
        let held = worker.permit(&long, false).await?;
        let next = worker.permit(&long, false);
        assert!(
            tokio::time::timeout(Duration::from_millis(10), next)
                .await
                .is_err()
        );
        for private in [false, true] {
            let permit =
                tokio::time::timeout(Duration::from_millis(100), worker.permit(&short, private))
                    .await??;
            drop(permit);
        }
        let private =
            tokio::time::timeout(Duration::from_millis(100), worker.permit(&long, true)).await??;
        assert_ne!(long_lane, worker.lane(&long, true));
        assert_ne!(worker.lane(&short, false), worker.lane(&short, true));
        assert_ne!(worker.lane(&short, true), worker.lane(&long, true));
        drop((held, private));
        for request in [
            json!({"messages":[{"content":[{"type":"image_url","image_url":{"url":"z".repeat(70_000)}}]}]}),
            json!({"prompt":["x".repeat(33_000), "y".repeat(33_000)]}),
            json!({"input":[{"text":"a".repeat(70_000)}]}),
            json!({"tools":[{"schema":"y".repeat(70_000)}]}),
        ] {
            assert_eq!(worker.lane(&request, false), long_lane);
        }
        Ok(())
    }
}
