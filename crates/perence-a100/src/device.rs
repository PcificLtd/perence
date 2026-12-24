#[cfg(all(test, feature = "ampere"))]
mod batches;
#[cfg(all(test, feature = "ampere"))]
const CHECKPOINT: (&str, &str, Format) = ("A100_CHECKPOINT", "qwen.a8", Format::Int8);

use anyhow::{Context, Result, bail, ensure};
use qwen4_core::{KvCacheDType, VOCAB_SIZE};
use std::ffi::{CStr, CString, c_char, c_void};
use std::os::fd::AsRawFd;
use std::path::Path;
use zeroize::Zeroize;

use crate::cache::{Ngrams, PAGE, Pool, Row, Update, WORDS};
use crate::policy::Ranked;
use crate::rules::{Filter, Rules};
use crate::weights::{Format, Image, Kind, PLE_TABLE};

#[repr(C)]
struct FrameView {
    rgb: *const u8,
    height: i32,
    width: i32,
}

#[repr(C)]
struct Entry {
    name: *const c_char,
    offset: usize,
    bytes: usize,
    width: usize,
    kind: i32,
}

unsafe extern "C" {
    fn q4_native_session_bytes(dev: *const c_void, len: usize) -> usize;
    fn q4_native_session(
        dev: *mut c_void,
        slot: i32,
        len: i32,
        pages: *const i32,
        data: *mut u8,
        size: usize,
        restore: i32,
    ) -> i32;
    fn q4_native_error() -> *const c_char;
    fn q4_native_create(
        out: *mut *mut c_void,
        fd: i32,
        offset: usize,
        bytes: usize,
        entries: *const Entry,
        count: i32,
        slots: i32,
        pages: i32,
        chunk: i32,
        graphs: i32,
        memory: *mut usize,
        reserved: *mut usize,
    ) -> i32;
    fn q4_native_shortlist(dev: *mut c_void, ids: *const i32, count: i32, bytes: *mut usize)
    -> i32;
    fn q4_native_propose(
        dev: *mut c_void,
        anchors: *const Row,
        batch: i32,
        steps: i32,
        shortlist: i32,
        temps: *const f32,
        uniforms: *const f32,
        out: *mut i32,
        ids: *mut i32,
        probs: *mut f32,
    ) -> i32;
    fn q4_native_commit(dev: *mut c_void, take: *const i32, batch: i32, len: i32) -> i32;
    fn q4_native_image(
        dev: *mut c_void,
        frames: *const FrameView,
        count: i32,
        h: i32,
        w: i32,
        offset: i32,
    ) -> i32;
    fn q4_native_destroy(dev: *mut c_void, counts: *mut u64) -> usize;
    fn q4_native_map(dev: *mut c_void, slot: i32, start: i32, pages: *const i32, count: i32)
    -> i32;
    fn q4_native_fork(dev: *mut c_void, src: i32, dst: i32, old_page: i32, new_page: i32) -> i32;
    fn q4_native_scrub(dev: *mut c_void, pages: *const i32, count: i32) -> i32;
    fn q4_native_rank(
        dev: *mut c_void,
        filters: *const Filter,
        count: i32,
        masks: *const u32,
        words: i32,
        out: *mut Ranked,
    ) -> i32;
    fn q4_native_step(
        dev: *mut c_void,
        rows: *const Row,
        ng: *const u16,
        batch: i32,
        len: i32,
        tail: i32,
        outputs: i32,
        mode: i32,
        result: *mut c_void,
        poll: unsafe extern "C" fn(*const c_void, i32) -> bool,
        context: *const c_void,
    ) -> i32;
}

fn check(code: i32) -> Result<()> {
    if code != 0 {
        let text = unsafe { CStr::from_ptr(q4_native_error()) }.to_string_lossy();
        bail!("Qwen4 device error: {text}");
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Output {
    None,
    Greedy,
    Ranked,
    Logits,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct Prompt {
    pub rows: usize,
    pub count: usize,
    pub save: bool,
    pub emit: bool,
    pub feed: bool,
}

struct Interrupt<'a> {
    closed: &'a dyn Fn(usize) -> bool,
    stopped: std::cell::Cell<Option<usize>>,
}

unsafe extern "C" fn interrupted(context: *const c_void, layer: i32) -> bool {
    let watch = unsafe { &*context.cast::<Interrupt<'_>>() };
    watch.poll(layer as usize)
}

impl Interrupt<'_> {
    fn poll(&self, layer: usize) -> bool {
        if (self.closed)(layer) {
            self.stopped.set(Some(layer));
            return true;
        }
        false
    }
}

#[derive(Clone, Copy)]
enum Pass<'a> {
    Forward,
    Verify(Prompt),
    Pack(Prompt),
    Prefill(bool, &'a Interrupt<'a>),
    Replay,
}

impl Pass<'_> {
    fn prompt(self) -> Prompt {
        match self {
            Self::Verify(p) | Self::Pack(p) => p,
            _ => Prompt::default(),
        }
    }

    fn bits(self) -> i32 {
        match self {
            Self::Forward => 0,
            Self::Verify(p) | Self::Pack(p) => {
                8 * i32::from(matches!(self, Self::Verify(_)))
                    + 16 * i32::from(p.save)
                    + 64 * i32::from(p.emit)
                    + 128 * i32::from(p.count > 1)
            }
            Self::Prefill(save, _) => 16 * i32::from(save),
            Self::Replay => 32,
        }
    }
}

#[derive(Default)]
pub struct Proposals {
    pub tokens: Vec<i32>,
    pub ids: Vec<i32>,
    pub probs: Vec<f32>,
}

unsafe extern "C" {
    fn cudaHostAlloc(ptr: *mut *mut c_void, bytes: usize, flags: u32) -> i32;
    fn cudaFreeHost(ptr: *mut c_void) -> i32;
    fn cudaDeviceSynchronize() -> i32;
    fn cudaGetLastError() -> i32;
}

enum Features {
    Pinned(std::ptr::NonNull<u16>, usize),
    Ordinary(Vec<u16>),
}

impl Features {
    fn new(format: Format, chunk: usize) -> Self {
        let words = chunk * WORDS;
        if format == Format::Fp8 {
            let mut memory = std::ptr::null_mut();
            if unsafe { cudaHostAlloc(&mut memory, words * 2, 0) } == 0 {
                if let Some(ptr) = std::ptr::NonNull::new(memory.cast::<u16>()) {
                    unsafe { ptr.as_ptr().write_bytes(0, words) };
                    return Self::Pinned(ptr, words);
                }
            } else {
                unsafe { cudaGetLastError() };
            }
        }
        Self::Ordinary(vec![0; words])
    }

    fn slice(&mut self) -> &mut [u16] {
        match self {
            Self::Pinned(ptr, len) => unsafe { std::slice::from_raw_parts_mut(ptr.as_ptr(), *len) },
            Self::Ordinary(data) => data,
        }
    }
}

impl Drop for Features {
    fn drop(&mut self) {
        self.slice().zeroize();
        if let Self::Pinned(ptr, _) = self {
            unsafe { cudaFreeHost(ptr.as_ptr().cast()) };
        }
    }
}

pub struct Device {
    pub proposals: Proposals,
    drafting: bool,
    images: usize,
    pending: Vec<(usize, usize)>,
    saved: Vec<bool>,
    verified: usize,
    dev: *mut c_void,
    image: Image,
    kv_format: KvCacheDType,
    pub(crate) capacity: usize,
    table_offset: usize,
    ngrams: Ngrams,
    features: Features,
    pub picks: Vec<i32>,
    pub logits: Vec<f32>,
    pub ranked: Vec<Ranked>,
    pub rules: Rules,
    pool: Pool,
    pub chunk: usize,
    slots: usize,
    pub bytes: usize,
    pub kv_reserved: usize,
    pub index_reserved: usize,
}

impl Drop for Device {
    fn drop(&mut self) {
        let mut counts = [0u64; 5];
        let peak = unsafe { q4_native_destroy(self.dev, counts.as_mut_ptr()) };
        eprintln!(
            "peak_kv_bytes={} peak_device_bytes={} target_replays={} draft_replays={} peak_state_bytes={} peak_index_bytes={}",
            peak,
            self.bytes + counts[3] as usize,
            counts[0],
            counts[1],
            counts[2],
            counts[4]
        );
    }
}

fn values<const N: usize>(image: &Image, name: &str) -> Result<[i64; N]> {
    let item = image.tensor(&format!(
        "model.language_model.layers.1.ple.ple_embedding.{name}"
    ))?;
    ensure!(
        item.kind == Kind::I64 && item.bytes == N * 8,
        "bad metadata {name}"
    );
    let data = &image.data()[item.offset..item.offset + item.bytes];
    Ok(std::array::from_fn(|i| {
        i64::from_le_bytes(data[i * 8..i * 8 + 8].try_into().unwrap())
    }))
}

impl Device {
    pub fn open(
        path: &Path,
        slots: usize,
        capacity: usize,
        chunk: usize,
        graphs: bool,
        drafting: bool,
    ) -> Result<Self> {
        Self::open_for(
            path,
            slots,
            capacity,
            chunk,
            graphs,
            drafting,
            (Format::Int8, KvCacheDType::BF16),
        )
    }

    pub fn open_for(
        path: &Path,
        slots: usize,
        capacity: usize,
        chunk: usize,
        graphs: bool,
        drafting: bool,
        target: (Format, KvCacheDType),
    ) -> Result<Self> {
        let (format, cache) = target;
        ensure!(
            format == Format::Fp8 || cache == KvCacheDType::BF16,
            "Ampere requires a BF16 cache"
        );
        ensure!((1..=128).contains(&slots), "invalid state capacity");
        let pool = if format == Format::Fp8 {
            Pool::hopper(slots, capacity)?
        } else {
            Pool::new(slots, capacity)?
        };
        ensure!((slots..=8192).contains(&chunk), "invalid batch size");
        ensure!(!drafting || chunk >= 8, "DFlash2 requires at least 8 rows");
        let image = format.open(path)?;
        let table = image.tensor(PLE_TABLE)?;
        let table_offset = table.offset;
        let ngrams = Ngrams {
            factors: values(&image, "layer_multipliers")?,
            sizes: values(&image, "ngram_heads_vocab_sizes")?,
            offsets: values(&image, "ngram_heads_offsets")?,
        };
        for (&n, &offset) in ngrams.sizes.iter().zip(&ngrams.offsets) {
            ensure!(
                n > 0
                    && offset >= 0
                    && n.checked_add(offset)
                        .is_some_and(|end| end as usize <= table.shape[0]),
                "invalid lexical range"
            );
        }
        let names: Vec<_> = image
            .tensors()
            .keys()
            .map(|k| CString::new(k.as_str()))
            .collect::<Result<_, _>>()?;
        let entries: Vec<_> = image
            .tensors()
            .values()
            .zip(&names)
            .filter(|(t, _)| t.offset < table_offset)
            .map(|(t, name)| Entry {
                name: name.as_ptr(),
                offset: t.offset,
                bytes: t.bytes,
                width: *t.shape.last().unwrap_or(&1),
                kind: match t.kind {
                    Kind::I8 => 0,
                    Kind::E4M3 => 4,
                    Kind::BF16 => 1,
                    Kind::F32 => 2,
                    Kind::I64 => 3,
                },
            })
            .collect();
        let (file, offset) = image.source();
        let mut dev = std::ptr::null_mut();
        let mut bytes = 0;
        let mut reserved = [0; 2];
        let mut create = || {
            check(unsafe {
                q4_native_create(
                    &mut dev,
                    file.as_raw_fd(),
                    offset,
                    table_offset,
                    entries.as_ptr(),
                    entries.len().try_into()?,
                    slots as i32,
                    (pool.available() / PAGE) as i32,
                    chunk as i32,
                    i32::from(graphs)
                        | (i32::from(drafting) << 1)
                        | (i32::from(cache == KvCacheDType::FP8E4M3) << 2),
                    &mut bytes,
                    reserved.as_mut_ptr(),
                )
            })
        };
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::MetadataExt;
            if format == Format::Fp8
                && file
                    .metadata()
                    .is_ok_and(|m| m.uid() == unsafe { libc::geteuid() })
            {
                crate::resident::overlap(&image.data()[table_offset..], create)?;
            } else {
                create()?;
            }
        }
        #[cfg(not(target_os = "linux"))]
        create()?;
        Ok(Self {
            dev,
            drafting,
            images: 0,
            proposals: Proposals::default(),
            pending: Vec::new(),
            saved: vec![false; slots],
            verified: 0,
            image,
            kv_format: cache,
            capacity,
            table_offset,
            ngrams,
            features: Features::new(format, chunk),
            picks: vec![],
            logits: vec![],
            ranked: vec![],
            rules: Rules::default(),
            pool,
            chunk,
            slots,
            bytes,
            kv_reserved: reserved[0],
            index_reserved: reserved[1],
        })
    }

    pub fn position(&self, slot: usize) -> usize {
        self.pool.len(slot)
    }
    pub fn available(&self) -> usize {
        self.pool.available()
    }

    fn apply(dev: *mut c_void, slot: usize, u: Update<'_>) -> Result<()> {
        if !u.pages.is_empty() {
            check(unsafe {
                q4_native_map(
                    dev,
                    slot as i32,
                    u.start as i32,
                    u.pages.as_ptr(),
                    u.pages.len() as i32,
                )
            })?;
        }
        Ok(())
    }

    pub fn fork(&mut self, src: usize, dst: usize) -> Result<()> {
        self.idle()?;
        let changes = self.pool.fork(src, dst)?;
        self.saved[dst] = self.saved[src];
        let (from, to) = changes.tail.unwrap_or((-1, -1));
        Self::apply(self.dev, dst, changes)?;
        check(unsafe { q4_native_fork(self.dev, src as i32, dst as i32, from, to) })
    }

    pub fn clear(&mut self, slot: usize) -> Result<()> {
        self.idle()?;
        let pages = self.pool.release(slot)?;
        self.saved[slot] = false;
        check(unsafe { q4_native_fork(self.dev, -1, slot as i32, -1, -1) })?;
        if !pages.is_empty() {
            check(unsafe { q4_native_scrub(self.dev, pages.as_ptr(), pages.len() as i32) })?;
        }
        Ok(())
    }

    fn idle(&self) -> Result<()> {
        ensure!(self.pending.is_empty(), "missing speculative commit");
        Ok(())
    }

    pub fn set_shortlist(&mut self, ids: &[i32]) -> Result<()> {
        self.idle()?;
        check(unsafe {
            q4_native_shortlist(
                self.dev,
                ids.as_ptr(),
                ids.len().try_into()?,
                &mut self.bytes,
            )
        })
    }

    pub fn propose(
        &mut self,
        anchors: &[Row],
        steps: usize,
        shortlist: bool,
        random: Option<(&[f32], &[f32])>,
    ) -> Result<()> {
        self.idle()?;
        let batch = anchors.len();
        ensure!(
            self.drafting
                && (1..=7).contains(&steps)
                && batch > 0
                && batch <= 64
                && batch <= self.slots
                && batch * 8 <= self.chunk,
            "invalid proposal shape"
        );
        for anchor in anchors {
            let slot = anchor.slot as usize;
            ensure!(
                slot < self.slots
                    && anchor.pos > 0
                    && self.position(slot) == anchor.pos as usize
                    && (0..VOCAB_SIZE as i32).contains(&anchor.token),
                "bad anchor"
            );
        }
        let n = batch * steps;
        let p = &mut self.proposals;
        p.tokens.resize(n, 0);
        let (ts, us) = if let Some((t, u)) = random {
            ensure!(
                t.len() == batch
                    && u.len() == n
                    && t.iter().all(|&x| x.is_finite() && x >= 0.)
                    && u.iter().all(|x| (0.0..1.0).contains(x)),
                "invalid sampling arrays"
            );
            p.ids.resize(n * 16, 0);
            p.probs.resize(n * 16, 0.);
            (t.as_ptr(), u.as_ptr())
        } else {
            p.ids.clear();
            p.probs.clear();
            (std::ptr::null(), std::ptr::null())
        };
        check(unsafe {
            q4_native_propose(
                self.dev,
                anchors.as_ptr(),
                batch as i32,
                steps as i32,
                shortlist.into(),
                ts,
                us,
                p.tokens.as_mut_ptr(),
                p.ids.as_mut_ptr(),
                p.probs.as_mut_ptr(),
            )
        })?;
        ensure!(
            p.tokens
                .iter()
                .all(|&id| (0..VOCAB_SIZE as i32).contains(&id)),
            "invalid proposal"
        );
        Ok(())
    }

    pub fn encode_images(&mut self, frames: &[crate::resize::Frame]) -> Result<()> {
        self.idle()?;
        ensure!((1..=4).contains(&frames.len()), "bad image count");
        let (t, h, w) = frames[0].grid_thw;
        ensure!(
            t == 1
                && (2..=4096).contains(&h)
                && (2..=4096).contains(&w)
                && h.is_multiple_of(2)
                && w.is_multiple_of(2)
                && frames.len() * h * w <= 4096
                && self.images + frames.len() * h * w / 4 <= 8192,
            "bad vision geometry"
        );
        let mut views = Vec::with_capacity(frames.len());
        for img in frames {
            let (sw, sh) = img.rgb.dimensions();
            ensure!(
                img.grid_thw == (t, h, w)
                    && (1..=48 * h as u32).contains(&sh)
                    && (1..=48 * w as u32).contains(&sw),
                "bad frame size"
            );
            views.push(FrameView {
                rgb: img.rgb.as_raw().as_ptr(),
                height: sh as i32,
                width: sw as i32,
            });
        }
        check(unsafe {
            q4_native_image(
                self.dev,
                views.as_ptr(),
                views.len() as i32,
                h as i32,
                w as i32,
                self.images as i32,
            )
        })?;
        self.images += frames.len() * h * w / 4;
        Ok(())
    }

    pub fn clear_images(&mut self) -> Result<()> {
        check(unsafe { q4_native_image(self.dev, std::ptr::null(), 0, 0, 0, self.images as i32) })?;
        self.images = 0;
        Ok(())
    }

    pub fn commit(&mut self, take: &[i32]) -> Result<()> {
        let len = self.verified;
        ensure!(
            !take.is_empty()
                && take.len() == self.pending.len()
                && take.iter().all(|&x| (1..=len as i32).contains(&x)),
            "invalid verified lengths"
        );
        check(unsafe { q4_native_commit(self.dev, take.as_ptr(), take.len() as i32, len as i32) })?;
        for ((slot, pos), &n) in self.pending.drain(..).zip(take) {
            if n as usize != len {
                let pages = self.pool.rewind(slot, pos + n as usize)?;
                if !pages.is_empty() {
                    check(unsafe {
                        q4_native_scrub(self.dev, pages.as_ptr(), pages.len() as i32)
                    })?;
                }
            }
        }
        self.verified = 0;
        Ok(())
    }

    pub fn step(&mut self, rows: &[Row], len: usize, output: Output, all: bool) -> Result<()> {
        self.execute(rows, len, output, all, Pass::Forward, self.drafting)
    }

    pub fn prefill(
        &mut self,
        rows: &[Row],
        output: Output,
        feed: bool,
        save: bool,
        closed: &dyn Fn(usize) -> bool,
    ) -> Result<Option<usize>> {
        let watch = Interrupt {
            closed,
            stopped: std::cell::Cell::new(None),
        };
        self.execute(
            rows,
            rows.len(),
            output,
            false,
            Pass::Prefill(save, &watch),
            feed && self.drafting,
        )?;
        if watch.stopped.get().is_some() {
            self.rules.clear();
            self.clear(rows[0].slot as usize)?;
        }
        Ok(watch.stopped.get())
    }

    pub fn pack(&mut self, rows: &[Row], output: Output, prompt: Prompt) -> Result<()> {
        ensure!(
            prompt.rows == rows.len() && prompt.count >= 2,
            "bad prompt group"
        );
        self.execute(
            rows,
            1,
            output,
            false,
            Pass::Pack(prompt),
            self.drafting && prompt.feed,
        )
    }

    pub fn replay(&mut self, row: Row, output: Output) -> Result<()> {
        let slot = row.slot as usize;
        ensure!(
            self.saved.get(slot) == Some(&true)
                && row.pos >= 0
                && self.pool.len(slot) == row.pos as usize + 1
                && output != Output::None,
            "missing prefix state"
        );
        self.idle()?;
        self.submit(&[row], 1, 1, output, Pass::Replay, false)
    }

    pub fn verify(&mut self, rows: &[Row], len: usize, output: Output) -> Result<()> {
        self.verify_with_prefill(rows, len, output, Prompt::default())
    }

    pub(crate) fn verify_with_prefill(
        &mut self,
        rows: &[Row],
        len: usize,
        output: Output,
        prompt: Prompt,
    ) -> Result<()> {
        let n = rows
            .len()
            .checked_sub(prompt.rows)
            .context("bad prompt tail")?;
        ensure!(
            self.drafting
                && (2..=8).contains(&len)
                && n / len <= 64
                && n / len <= self.chunk / 8
                && (prompt.rows > 0 || prompt == Prompt::default())
                && output != Output::None,
            "bad verification shape"
        );
        self.execute(rows, len, output, true, Pass::Verify(prompt), prompt.feed)?;
        self.verified = len;
        self.pending.extend(
            rows[..n]
                .chunks_exact(len)
                .map(|r| (r[0].slot as usize, r[0].pos as usize)),
        );
        Ok(())
    }

    fn execute(
        &mut self,
        rows: &[Row],
        len: usize,
        output: Output,
        all: bool,
        pass: Pass<'_>,
        feed: bool,
    ) -> Result<()> {
        self.idle()?;
        let prompt = pass.prompt();
        let n = rows
            .len()
            .checked_sub(prompt.rows)
            .context("bad prompt size")?;
        ensure!(
            len > 0
                && (n > 0 || matches!(pass, Pass::Pack(_)))
                && rows.len() <= self.chunk
                && n.is_multiple_of(len)
                && prompt.count <= 64,
            "invalid batch geometry"
        );
        let tail = || rows[n..].chunk_by(|a, b| a.slot == b.slot);
        ensure!(
            tail().count() == prompt.count
                && (prompt.count <= 1 || rows[n..].iter().all(|r| r.pos < 2048)),
            "invalid prompt boundaries"
        );
        let sequences = || rows[..n].chunks_exact(len).chain(tail());
        let batch = n / len;
        ensure!(
            all || batch == 1 || len == 1 || output == Output::None,
            "last output requires one input sequence"
        );
        let mut used = [false; 256];
        let mut need = 0;
        for seq in sequences() {
            let slot = seq[0].slot as usize;
            ensure!(
                slot < self.slots && !used[slot],
                "invalid or duplicate slot"
            );
            used[slot] = true;
            let start = self.pool.len(slot);
            ensure!(
                start + seq.len() <= crate::cache::LIMIT,
                "context limit exceeded"
            );
            need += ((start + seq.len()).div_ceil(PAGE) - start.div_ceil(PAGE)) * PAGE;
            for (j, r) in seq.iter().enumerate() {
                ensure!(
                    r.slot as usize == slot
                        && r.pos as usize == start + j
                        && (0..VOCAB_SIZE as i32).contains(&r.token)
                        && (r.vision == -1 || (r.vision as usize) < self.images),
                    "invalid row"
                );
            }
        }
        ensure!(need <= self.pool.available(), "attention pool exhausted");
        let outputs = if output == Output::None {
            0
        } else if all || prompt.emit {
            n + if prompt.emit { prompt.count } else { 0 }
        } else {
            batch
        };
        ensure!(outputs <= 64.max(self.slots * 8), "too many logit rows");
        let table: &[u16] = bytemuck::try_cast_slice(&self.image.data()[self.table_offset..])
            .ok()
            .context("unaligned lexical table")?;
        if !self.ngrams.gather_rows(
            rows,
            table,
            &mut self.features.slice()[..rows.len() * WORDS],
            || matches!(pass, Pass::Prefill(_, watch) if len>=256 && watch.poll(0)),
        ) {
            return Ok(());
        }
        for seq in sequences() {
            let slot = seq[0].slot as usize;
            let changes = self.pool.extend(slot, seq[0].pos as usize + seq.len())?;
            Self::apply(self.dev, slot, changes)?;
            self.saved[slot] = matches!(pass, Pass::Prefill(true, _))
                || (prompt.save && rows[n..].iter().any(|r| r.slot as usize == slot));
        }
        self.submit(rows, len, outputs, output, pass, feed)
            .inspect_err(|_| {
                if matches!(self.features, Features::Pinned(..)) {
                    unsafe { cudaDeviceSynchronize() };
                }
            })
    }

    fn submit(
        &mut self,
        rows: &[Row],
        len: usize,
        outputs: usize,
        output: Output,
        pass: Pass<'_>,
        feed: bool,
    ) -> Result<()> {
        let batch = (rows.len() - pass.prompt().rows) / len;
        let (mode, result) = match output {
            Output::None => (0, std::ptr::null_mut()),
            Output::Greedy => {
                self.picks.resize(outputs, 0);
                (1, self.picks.as_mut_ptr().cast())
            }
            Output::Ranked => {
                ensure!(
                    self.rules.filters().len() == outputs,
                    "missing token filters"
                );
                self.ranked.resize(outputs, Ranked::default());
                (3, std::ptr::null_mut())
            }
            Output::Logits => {
                self.logits.resize(outputs * VOCAB_SIZE, 0.);
                (2, self.logits.as_mut_ptr().cast())
            }
        };
        let watch = match pass {
            Pass::Prefill(_, w) if len >= 256 => Some(w),
            _ => None,
        };
        check(unsafe {
            q4_native_step(
                self.dev,
                rows.as_ptr(),
                self.features.slice().as_ptr(),
                batch as i32,
                len as i32,
                pass.prompt().rows as i32,
                outputs as i32,
                mode + pass.bits() + i32::from(feed) * 4,
                result,
                interrupted,
                watch.map_or(std::ptr::null(), |w| std::ptr::from_ref(w).cast()),
            )
        })?;
        if watch.is_some_and(|w| w.stopped.get().is_some()) {
            return Ok(());
        }
        if output == Output::Ranked {
            self.rules.resolve(VOCAB_SIZE / 32)?;
            check(unsafe {
                q4_native_rank(
                    self.dev,
                    self.rules.filters().as_ptr(),
                    outputs as i32,
                    self.rules.words().as_ptr(),
                    self.rules.words().len() as i32,
                    self.ranked.as_mut_ptr(),
                )
            })?;
            self.rules.clear();
        }
        if output == Output::Greedy {
            ensure!(
                self.picks
                    .iter()
                    .all(|&id| (0..VOCAB_SIZE as i32).contains(&id)),
                "non-finite output"
            );
        }
        Ok(())
    }
}

impl Device {
    pub(crate) fn session_format(&self) -> ([u8; 32], KvCacheDType, bool) {
        (self.image.digest(), self.kv_format, self.drafting)
    }
}

impl crate::resume::State for Device {
    fn available(&self) -> usize {
        self.available()
    }

    fn bytes(&self, len: usize) -> usize {
        unsafe { q4_native_session_bytes(self.dev, len) }
    }

    fn transfer(&mut self, slot: usize, len: usize, body: &mut [u8], restore: bool) -> Result<()> {
        self.idle()?;
        ensure!(
            slot < self.slots && (64..=self.capacity).contains(&len) && len.is_multiple_of(64),
            "invalid session shape"
        );
        if restore {
            ensure!(self.position(slot) == 0, "session slot occupied");
            Self::apply(self.dev, slot, self.pool.extend(slot, len)?)?;
        } else {
            ensure!(
                self.position(slot) == len && self.saved[slot],
                "incomplete session"
            );
        }
        check(unsafe {
            q4_native_session(
                self.dev,
                slot as i32,
                len as i32,
                self.pool.pages(slot).as_ptr(),
                body.as_mut_ptr(),
                body.len(),
                i32::from(restore),
            )
        })?;
        self.saved[slot] = true;
        Ok(())
    }
}
