use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

fn resident(data: &[u8]) -> bool {
    let Ok(page) = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }) else {
        return false;
    };
    if page == 0 || data.is_empty() || !(data.as_ptr() as usize).is_multiple_of(page) {
        return false;
    }
    let mut pages = vec![0; data.len().div_ceil(page)];
    let rc = unsafe {
        libc::mincore(
            data.as_ptr().cast_mut().cast(),
            data.len(),
            pages.as_mut_ptr(),
        )
    };
    rc == 0 && pages.iter().all(|p| p & 1 == 1)
}

pub(crate) fn overlap<T>(data: &[u8], upload: impl FnOnce() -> T) -> T {
    const SPAN: usize = 32 << 20;
    let Ok(page) = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }) else {
        return upload();
    };
    if !page.is_power_of_two() || page > SPAN {
        return upload();
    }
    let skip = data.as_ptr().align_offset(page).min(data.len());
    let data = &data[skip..];
    let workers = thread::available_parallelism()
        .map_or(0, |n| n.get().saturating_sub(14))
        .min(10)
        .min(data.len().div_ceil(SPAN));
    let done = AtomicBool::new(false);
    thread::scope(|scope| {
        for lane in 0..workers {
            let done = &done;
            let prepare = move || {
                for block in data.chunks(SPAN).skip(lane).step_by(workers) {
                    if done.load(Ordering::Relaxed) {
                        break;
                    }
                    if resident(block) {
                        std::hint::black_box(block.chunks(page).fold(0u8, |a, p| a ^ p[0]));
                    }
                }
            };
            if thread::Builder::new().spawn_scoped(scope, prepare).is_err() {
                break;
            }
        }
        let result = upload();
        done.store(true, Ordering::Relaxed);
        result
    })
}

#[cfg(test)]
mod tests {
    use memmap2::MmapMut;

    #[test]
    fn only_whole_resident_spans_can_be_prepared() {
        let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap();
        let mut memory = MmapMut::map_anon(page * 6).unwrap();
        memory[page] = 71;
        memory[page * 2] = 9;
        let memory = memory.make_read_only().unwrap();
        assert!(!super::resident(&memory[..]));
        assert!(super::resident(&memory[page..2 * page + 1]));
        assert!(super::resident(&memory[page..3 * page]));
        assert!(!super::resident(&memory[page..3 * page + 1]));
        assert!(!super::resident(&memory[page + 1..2 * page]));
        assert!(!super::resident(&[]));
        assert_eq!((memory[page], memory[2 * page]), (71, 9));
    }

    #[test]
    fn loader_returns_the_original_error_once_and_joins_the_workers() {
        let mut memory = MmapMut::map_anon(5 << 20).unwrap();
        memory.fill(42);
        let memory = memory.make_read_only().unwrap();
        let mut calls = 0;
        let result = super::overlap(&memory[4096..], || {
            calls += 1;
            Result::<(), _>::Err("upload")
        });
        assert_eq!(result, Err("upload"));
        assert_eq!(calls, 1);
        assert!(memory.iter().all(|&b| b == 42));
    }
}
