use std::panic::{UnwindSafe, catch_unwind, resume_unwind};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::thread::{self, JoinHandle};

pub(super) struct PrefixEraser<T> {
    requests: SyncSender<Option<T>>,
    finished: Receiver<thread::Result<()>>,
    worker: Option<JoinHandle<()>>,
}

impl<T: Send + UnwindSafe + 'static> PrefixEraser<T> {
    pub(super) fn start() -> Option<Self> {
        let (requests, incoming) = mpsc::sync_channel::<Option<T>>(0);
        let (done, finished) = mpsc::channel();
        let worker = thread::Builder::new()
            .name("prefix-erase".into())
            .spawn(move || {
                while let Ok(Some(rank)) = incoming.recv() {
                    let result = catch_unwind(|| drop(rank));
                    if done.send(result).is_err() {
                        break;
                    }
                }
            })
            .ok()?;
        Some(Self {
            requests,
            finished,
            worker: Some(worker),
        })
    }

    pub(super) fn release(&mut self, [local, other]: [T; 2]) {
        if self.requests.send(Some(other)).is_ok() {
            let here = catch_unwind(|| drop(local));
            let there = self.finished.recv().expect("prefix erase worker stopped");
            if let Err(payload) = here.and(there) {
                resume_unwind(payload);
            }
        }
    }
}

impl<T> PrefixEraser<T> {
    fn stop(&mut self) {
        if let Some(worker) = self.worker.take() {
            let _ = self.requests.send(None);
            let _ = worker.join();
        }
    }
}

impl<T> Drop for PrefixEraser<T> {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::PrefixEraser;
    use std::sync::{Arc, Mutex};
    use std::thread::{self, ThreadId};

    #[derive(Clone, Default)]
    struct Track(Arc<Mutex<Vec<ThreadId>>>);

    impl Drop for Track {
        fn drop(&mut self) {
            self.0.lock().unwrap().push(thread::current().id());
        }
    }

    #[test]
    fn both_releases_complete_and_reuse_the_same_worker() {
        let mut eraser = PrefixEraser::start().unwrap();
        let local = Track::default();
        let remote = Track::default();
        for n in 1..=4 {
            eraser.release([local.clone(), remote.clone()]);
            assert_eq!(*local.0.lock().unwrap(), vec![thread::current().id(); n]);
            let ids = remote.0.lock().unwrap().clone();
            assert_eq!(ids.len(), n);
            assert_ne!(ids[0], thread::current().id());
            assert!(ids.iter().all(|id| *id == ids[0]));
        }
    }

    #[test]
    fn disconnected_worker_releases_both_locally() {
        let mut eraser = PrefixEraser::start().unwrap();
        eraser.stop();
        let item = Track::default();
        eraser.release([item.clone(), item.clone()]);
        assert_eq!(*item.0.lock().unwrap(), vec![thread::current().id(); 2]);
    }

    #[test]
    fn no_erase_before_the_final_shared_reader_lets_go() {
        let mut eraser = PrefixEraser::start().unwrap();
        let value = Arc::new(Track::default());
        let log = Arc::clone(&value.0);
        eraser.release([Arc::clone(&value), Arc::clone(&value)]);
        assert!(log.lock().unwrap().is_empty());
        eraser.release([Arc::clone(&value), value]);
        assert_eq!(log.lock().unwrap().len(), 1);
    }

    struct Probe {
        panic_on_drop: bool,
        released: Arc<std::sync::atomic::AtomicBool>,
    }

    impl Drop for Probe {
        fn drop(&mut self) {
            assert!(!self.panic_on_drop, "injected release panic");
            self.released
                .store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }

    #[test]
    fn a_panicking_release_cannot_look_like_success_or_leave_a_stale_reply() {
        use std::panic::{AssertUnwindSafe, catch_unwind};
        use std::sync::atomic::{AtomicBool, Ordering};

        let mut eraser = PrefixEraser::start().unwrap();
        for fail_at in [1, 0, 2] {
            let released = [
                Arc::new(AtomicBool::new(false)),
                Arc::new(AtomicBool::new(false)),
            ];
            let pair = [0, 1].map(|i| Probe {
                panic_on_drop: i == fail_at,
                released: Arc::clone(&released[i]),
            });
            let result = catch_unwind(AssertUnwindSafe(|| eraser.release(pair)));
            assert_eq!(result.is_err(), fail_at != 2);
            for (i, value) in released.into_iter().enumerate() {
                assert_eq!(value.load(Ordering::SeqCst), i != fail_at);
            }
        }
    }
}
