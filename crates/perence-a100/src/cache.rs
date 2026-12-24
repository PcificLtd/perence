use anyhow::{Context, Result, ensure};
use qwen4_core::VOCAB_SIZE;
use qwen4_server::qwen4_tokenizer::ENDOFTEXT_ID;
use std::{
    cmp::Reverse,
    collections::BinaryHeap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc::{
            TrySendError::{Disconnected, Full},
            sync_channel,
        },
    },
};

pub const PAGE: usize = 256;
pub const LIMIT: usize = 1 << 20;
pub const WORDS: usize = 2048;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Row {
    pub slot: i32,
    pub pos: i32,
    pub rope: i32,
    pub token: i32,
    pub prev: i32,
    pub prev2: i32,
    pub vision: i32,
    pub axes: i32,
}

impl Row {
    pub fn from_history(slot: usize, history: &[i32], pos: usize) -> Result<Self> {
        let token = *history.get(pos).context("missing token")?;
        ensure!(
            pos < LIMIT && (0..VOCAB_SIZE as i32).contains(&token),
            "invalid token or position"
        );
        let prev = if pos > 0 {
            history[pos - 1]
        } else {
            ENDOFTEXT_ID
        };
        let prev2 = if pos > 1 && prev != ENDOFTEXT_ID {
            history[pos - 2]
        } else {
            ENDOFTEXT_ID
        };
        Ok(Self {
            slot: slot.try_into()?,
            pos: pos as i32,
            rope: pos as i32,
            token,
            prev,
            prev2,
            vision: -1,
            axes: 0,
        })
    }
}

pub struct Ngrams {
    pub factors: [i64; 3],
    pub sizes: [i64; 16],
    pub offsets: [i64; 16],
}

impl Ngrams {
    pub fn indices(&self, r: &Row, ids: &mut [usize; 16]) {
        let a = self.factors[0].wrapping_mul(i64::from(r.token))
            ^ self.factors[1].wrapping_mul(i64::from(r.prev));
        let b = a ^ self.factors[2].wrapping_mul(i64::from(r.prev2));
        for (j, id) in ids.iter_mut().enumerate() {
            *id =
                (self.offsets[j] + (if j < 8 { a } else { b }).rem_euclid(self.sizes[j])) as usize;
        }
    }

    fn gather_block(&self, rows: &[Row], table: &[u16], dst: &mut [u16]) {
        const TILE: usize = 16;
        let table = table.as_chunks::<128>().0;
        let dst = dst.as_chunks_mut::<128>().0;
        let mut addresses = [[0usize; 16]; TILE];
        for (input, output) in rows.chunks(TILE).zip(dst.chunks_mut(TILE * 16)) {
            for (r, addr) in input.iter().zip(&mut addresses) {
                self.indices(r, addr);
            }
            for (out, &addr) in output.iter_mut().zip(addresses.as_flattened()) {
                let src = &table[addr];
                out[..64].copy_from_slice(&src[..64]);
                out[64..].copy_from_slice(&src[64..]);
            }
        }
    }

    pub fn gather_rows(
        &self,
        rows: &[Row],
        table: &[u16],
        dst: &mut [u16],
        mut cancelled: impl FnMut() -> bool,
    ) -> bool {
        assert_eq!(dst.len(), rows.len() * WORDS);
        let blocks = rows.chunks(64).zip(dst.chunks_mut(64 * WORDS));
        if rows.len() < 256 {
            for (block, slice) in blocks {
                if cancelled() {
                    return false;
                }
                self.gather_block(block, table, slice);
            }
            return true;
        }
        if cancelled() {
            return false;
        }
        let helpers = rows.len().div_ceil(256).clamp(2, 8) - 1;
        let stopped = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let (tx, rx) = sync_channel::<(&[Row], &mut [u16])>(helpers);
            let queue = Arc::new(Mutex::new(rx));
            for _ in 0..helpers {
                let rx = Arc::clone(&queue);
                let stopped = &stopped;
                let worker = move || loop {
                    let Ok((block, slice)) = rx.lock().unwrap().recv() else {
                        break;
                    };
                    if stopped.load(Ordering::Relaxed) {
                        break;
                    }
                    self.gather_block(block, table, slice);
                };
                if std::thread::Builder::new()
                    .spawn_scoped(scope, worker)
                    .is_err()
                {
                    break;
                }
            }
            drop(queue);
            for (i, job) in blocks.enumerate() {
                if i != 0 && cancelled() {
                    stopped.store(true, Ordering::Relaxed);
                    return false;
                }
                if let Err(Full((block, slice)) | Disconnected((block, slice))) = tx.try_send(job) {
                    self.gather_block(block, table, slice);
                }
            }
            true
        })
    }
}

#[derive(Default)]
struct Slot {
    pages: Vec<i32>,
    len: usize,
}

pub struct Pool {
    slots: Vec<Slot>,
    free: BinaryHeap<Reverse<i32>>,
    refs: Vec<u32>,
}

pub struct Update<'a> {
    pub start: usize,
    pub pages: &'a [i32],
    pub tail: Option<(i32, i32)>,
}

impl Pool {
    pub fn new(slots: usize, capacity: usize) -> Result<Self> {
        Self::reserve(slots, capacity, 0)
    }

    pub fn hopper(slots: usize, capacity: usize) -> Result<Self> {
        let tail = if capacity == LIMIT && slots > 1 {
            64
        } else {
            0
        };
        Self::reserve(slots, capacity, tail)
    }

    fn reserve(slots: usize, capacity: usize, tail: usize) -> Result<Self> {
        ensure!(
            (1..=256).contains(&slots)
                && (PAGE..=LIMIT).contains(&capacity)
                && capacity.is_multiple_of(PAGE),
            "invalid page pool geometry"
        );
        let n = capacity / PAGE + tail;
        Ok(Self {
            slots: (0..slots).map(|_| Slot::default()).collect(),
            free: (0..n as i32).map(Reverse).collect(),
            refs: vec![0; n],
        })
    }
    #[cfg(feature = "native")]
    pub(crate) fn pages(&self, slot: usize) -> &[i32] {
        &self.slots[slot].pages
    }

    pub fn len(&self, slot: usize) -> usize {
        self.slots[slot].len
    }
    pub fn available(&self) -> usize {
        self.free.len() * PAGE
    }
    pub fn extend(&mut self, slot: usize, len: usize) -> Result<Update<'_>> {
        let s = self.slots.get_mut(slot).context("unknown slot")?;
        ensure!(len >= s.len && len <= LIMIT, "invalid sequence length");
        let start = s.pages.len();
        let extra = len.div_ceil(PAGE) - start;
        ensure!(self.free.len() >= extra, "attention capacity exhausted");
        for _ in 0..extra {
            let Reverse(p) = self.free.pop().unwrap();
            self.refs[p as usize] = 1;
            s.pages.push(p);
        }
        s.len = len;
        Ok(Update {
            start,
            pages: &s.pages[start..],
            tail: None,
        })
    }
    pub fn fork(&mut self, src: usize, dst: usize) -> Result<Update<'_>> {
        ensure!(
            src != dst && self.slots.get(dst).is_some_and(|s| s.len == 0),
            "fork destination must be empty"
        );
        let s = self.slots.get(src).context("unknown slot")?;
        let len = s.len;
        let full = len / PAGE;
        let tail = if !len.is_multiple_of(PAGE) {
            Some((
                s.pages[full],
                self.free.pop().context("no page for mutable tail")?.0,
            ))
        } else {
            None
        };
        let mut pages = s.pages[..full].to_vec();
        for &p in &pages {
            self.refs[p as usize] += 1;
        }
        if let Some((_, p)) = tail {
            pages.push(p);
            self.refs[p as usize] = 1;
        }
        self.slots[dst] = Slot { pages, len };
        Ok(Update {
            start: 0,
            pages: &self.slots[dst].pages,
            tail,
        })
    }
    pub fn rewind(&mut self, slot: usize, len: usize) -> Result<Vec<i32>> {
        let s = self.slots.get_mut(slot).context("unknown slot")?;
        ensure!(len <= s.len, "cannot rewind past end");
        if !len.is_multiple_of(PAGE) {
            ensure!(
                self.refs[s.pages[len / PAGE] as usize] == 1,
                "cannot overwrite a shared prefix"
            );
        }
        s.len = len;
        let mut scrub = Vec::new();
        for p in s.pages.drain(len.div_ceil(PAGE)..) {
            let n = &mut self.refs[p as usize];
            *n -= 1;
            if *n == 0 {
                self.free.push(Reverse(p));
                scrub.push(p);
            }
        }
        Ok(scrub)
    }
    pub fn release(&mut self, slot: usize) -> Result<Vec<i32>> {
        self.rewind(slot, 0)
    }
}
