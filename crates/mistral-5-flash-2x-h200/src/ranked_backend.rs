use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{Result, bail, ensure};
use zeroize::{Zeroize, Zeroizing};

use crate::cache::L2DeviceLimits;
use crate::contracts::{
    DcpPartial, DeviceInfo, ForwardBackend, GdpSlotHandle, ImageInput, KvPageHandle, KvPageWindow,
    PhysicalCheckpoint, PrefillBatchLimits, PrefillSequence, SamplingRequest, SharedRankSnapshot,
    TokenEvent, VisionEmbeddingOverride, VisionPatchBatch,
};
use crate::flash422b_ffi::{
    Flash422bIpcExport, Flash422bRuntime, Flash422bRuntimeConfig, FlashTensorTable,
};
use crate::model_config::{HIDDEN, ParallelMode, TensorGroup};
use crate::runtime_glue::{BootAllocationOwner, BootGroupBinder, BootTensorBinding};

const WORKER_TIMEOUT: Duration = Duration::from_secs(120);

#[test]
fn checkpoint_hugepage_hints_never_cross_allocation_boundaries() {
    const LARGE: usize = 2 << 20;
    let mut bytes = vec![0u8; LARGE * 6];
    for offset in [0, 1, 4095, 4096, 65537, LARGE - 1] {
        for len in [
            0,
            4096,
            LARGE - 1,
            LARGE,
            LARGE + 1,
            2 * LARGE,
            4 * LARGE + 7,
        ] {
            let target = &mut bytes[offset..offset + len];
            let begin = target.as_ptr().addr();
            let end = begin + len;
            let extent = checkpoint_hugepage_extent(target);
            let expected = (end / LARGE).saturating_sub(begin.div_ceil(LARGE));
            assert_eq!(extent.len(), expected * LARGE);
            if !extent.is_empty() {
                assert_eq!(extent.as_ptr().addr() % LARGE, 0);
                assert!(extent.as_ptr().addr() >= begin);
                assert!(extent.as_ptr().addr() + extent.len() <= end);
            }
        }
    }
}

fn checkpoint_hugepage_extent(bytes: &mut [u8]) -> &mut [u8] {
    const LARGE: usize = 2 << 20;
    let start = bytes.as_ptr().align_offset(LARGE).min(bytes.len());
    let length = (bytes.len() - start) / LARGE * LARGE;
    &mut bytes[start..start + length]
}

pub use crate::contracts::RankSnapshot;

impl RankSnapshot {
    pub fn read(size: usize, writer: impl FnOnce(&mut [u8]) -> Result<()>) -> Result<Self> {
        let mut bytes = Self(vec![0; size]);
        let pages = checkpoint_hugepage_extent(&mut bytes);
        if !pages.is_empty() {
            crate::host_runtime::advise_hugepage(pages.as_mut_ptr(), pages.len());
        }
        writer(&mut bytes)?;
        Ok(bytes)
    }
}

fn shared_snapshots(snapshots: &[Vec<u8>; 2]) -> [SharedRankSnapshot; 2] {
    snapshots
        .each_ref()
        .map(|rank| Arc::new(RankSnapshot(rank.clone())))
}

pub trait RankRuntime: ForwardBackend + Send + Sized + 'static {
    type Config: Send + 'static;
    const SUPPORTS_CONFIGURED_MTP: bool = false;
    const COMMITS_DCP_COMBINE: bool = false;
    const SUPPORTS_SCRUB_BATCH: bool = false;
    const SUPPORTS_DRAFT_RESTART: bool = false;

    fn advance_with_draft(
        &mut self,
        _slot: GdpSlotHandle,
        _page: KvPageHandle,
        _token: u32,
    ) -> Result<()> {
        bail!("rank runtime does not support draft restart")
    }

    fn scrub_batch(&mut self, _slots: &[GdpSlotHandle]) -> Result<()> {
        bail!("rank runtime does not support batch scrubs")
    }

    fn prefill_limits(_: &Self::Config) -> Option<PrefillBatchLimits> {
        None
    }

    fn prefill_batch(&mut self, _prompts: &[PrefillSequence]) -> Result<()> {
        bail!("rank runtime does not support grouped prefill")
    }

    fn create(config: Self::Config) -> Result<Self>;
    fn bind_table(&mut self, table: &FlashTensorTable, group: TensorGroup) -> Result<()>;

    fn prefill_chunk_with_overrides(
        &mut self,
        slot: GdpSlotHandle,
        pages: &[KvPageHandle],
        tokens: &[u32],
        overrides: &[VisionEmbeddingOverride],
    ) -> Result<()> {
        if overrides.is_empty() {
            self.prefill_chunk(slot, pages, tokens)
        } else {
            let _ = (slot, pages, tokens, overrides);
            bail!("rank runtime does not support vision embedding overrides")
        }
    }

    fn prepare_vision(&mut self, images: Vec<ImageInput>) -> Result<Vec<VisionPatchBatch>> {
        let _ = images;
        bail!("rank runtime does not support native vision preprocessing")
    }

    fn vision_encode(&mut self, patches: &VisionPatchBatch, output: &mut [u16]) -> Result<()> {
        let _ = (patches, output);
        bail!("rank runtime does not support vision encoding")
    }

    fn scrub_vision(&mut self) -> Result<()> {
        Ok(())
    }

    fn checkpoint_state(&self, slot: GdpSlotHandle) -> Result<RankSnapshot> {
        RankRuntime::snapshot_state(self, slot).map(RankSnapshot)
    }

    fn snapshot_state(&self, slot: GdpSlotHandle) -> Result<Vec<u8>> {
        ForwardBackend::snapshot_state(self, slot)
    }

    fn restore_state(
        &mut self,
        slot: GdpSlotHandle,
        pages: &[KvPageHandle],
        snapshot: &[u8],
    ) -> Result<()> {
        ForwardBackend::restore_state(self, slot, pages, snapshot)
    }

    fn verify_state(
        &self,
        slot: GdpSlotHandle,
        pages: &[KvPageHandle],
        snapshot: &[u8],
    ) -> Result<()> {
        ForwardBackend::verify_state(self, slot, pages, snapshot)
    }

    fn mirror_owner(owner: &BootAllocationOwner, target_rank: u32) -> Result<BootAllocationOwner> {
        let _ = (owner, target_rank);
        bail!("rank runtime does not support mirrored allocations")
    }

    fn commit_current_partial(
        &mut self,
        slot: GdpSlotHandle,
        token: u32,
        logprob: f32,
    ) -> Result<()>;

    fn close(&mut self) -> Result<()> {
        Ok(())
    }

    fn l2_limits(&self) -> Result<L2DeviceLimits> {
        bail!("rank runtime has no L2 readback")
    }

    fn set_l2_cap(&mut self, persisting_cap_bytes: u64) -> Result<()> {
        let _ = persisting_cap_bytes;
        bail!("rank runtime does not support L2 cap tuning")
    }

    fn bind_peer_ipc(
        &mut self,
        peer_input: usize,
        peer_output: usize,
        peer_doorbell: usize,
        local_doorbell: usize,
    ) -> Result<()> {
        let _ = (peer_input, peer_output, peer_doorbell, local_doorbell);
        bail!("rank runtime does not support peer IPC binding")
    }

    fn export_peer_ipc(&self) -> Result<Flash422bIpcExport> {
        bail!("rank runtime does not support peer IPC export")
    }

    fn open_peer_ipc(&mut self, peer_export: &Flash422bIpcExport) -> Result<()> {
        let _ = peer_export;
        bail!("rank runtime does not support peer IPC open")
    }

    fn set_green_ctx_split(&mut self, decode_sm_count: u32, prefill_sm_count: u32) -> Result<()> {
        let _ = (decode_sm_count, prefill_sm_count);
        bail!("rank runtime does not support Green Context splits")
    }

    fn prefill_with_logits(
        &mut self,
        slot: GdpSlotHandle,
        pages: &[KvPageHandle],
        tokens: &[u32],
        overrides: &[VisionEmbeddingOverride],
        emit_logits: bool,
    ) -> Result<()> {
        let _ = emit_logits;
        self.prefill_chunk_with_overrides(slot, pages, tokens, overrides)
    }

    fn prefill_window(
        &mut self,
        slot: GdpSlotHandle,
        pages: &KvPageWindow,
        tokens: &[u32],
        overrides: &[VisionEmbeddingOverride],
        emit_logits: bool,
    ) -> Result<()> {
        self.prefill_with_logits(slot, pages, tokens, overrides, emit_logits)
    }

    fn mtp_window(
        &mut self,
        slot: GdpSlotHandle,
        pages: &KvPageWindow,
        depth: u8,
        sampling: &SamplingRequest,
    ) -> Result<Vec<TokenEvent>> {
        self.mtp_draft_and_verify_with(slot, pages, depth, sampling)
    }

    fn mtp_batch_windows(
        &mut self,
        slots: &[GdpSlotHandle],
        pages: &[KvPageWindow],
        depths: &[u8],
        samplings: &[SamplingRequest],
    ) -> Result<Vec<Vec<TokenEvent>>> {
        let rows: Vec<&[KvPageHandle]> = pages.iter().map(AsRef::as_ref).collect();
        self.mtp_batch_with(slots, &rows, depths, samplings)
    }

    fn supports_decode_batch(&self) -> bool {
        false
    }

    fn supports_decode_batch_sampled(&self) -> bool {
        false
    }

    fn supports_mtp_batch(&self) -> bool {
        false
    }

    fn supports_restore_resident(&self) -> bool {
        false
    }

    fn restore_state_resident(
        &mut self,
        slot: GdpSlotHandle,
        pages: &[KvPageHandle],
        snapshot: &[u8],
    ) -> Result<()> {
        let _ = (slot, pages, snapshot);
        bail!("rank runtime does not support resident KV fast-path restore")
    }

    fn supports_verify_drafts(&self) -> bool {
        false
    }

    fn supports_verify_drafts_batch(&self) -> bool {
        false
    }

    fn verify_drafts_batch_with(
        &mut self,
        slots: &[GdpSlotHandle],
        pages: &[&[KvPageHandle]],
        drafts: &[&[u32]],
        samplings: &[SamplingRequest],
    ) -> Result<Vec<Vec<TokenEvent>>> {
        let _ = (slots, pages, drafts, samplings);
        bail!("rank runtime does not support batched lookup draft verification")
    }

    fn verify_drafts_with(
        &mut self,
        slot: GdpSlotHandle,
        pages: &[KvPageHandle],
        drafts: &[u32],
        request: &SamplingRequest,
    ) -> Result<Vec<TokenEvent>> {
        let _ = (slot, pages, drafts, request);
        bail!("rank runtime does not support lookup draft verification")
    }

    fn decode_batch(
        &mut self,
        slots: &[GdpSlotHandle],
        pages: &[KvPageHandle],
        tokens: &[u32],
    ) -> Result<Vec<TokenEvent>> {
        let _ = (slots, pages, tokens);
        bail!("rank runtime does not support batched decode")
    }

    fn decode_batch_sampled(
        &mut self,
        slots: &[GdpSlotHandle],
        pages: &[KvPageHandle],
        tokens: &[u32],
        samplings: &[SamplingRequest],
    ) -> Result<Vec<TokenEvent>> {
        let _ = (slots, pages, tokens, samplings);
        bail!("rank runtime does not support sampled batched decode")
    }

    fn mtp_batch_with(
        &mut self,
        slots: &[GdpSlotHandle],
        pages: &[&[KvPageHandle]],
        depths: &[u8],
        samplings: &[SamplingRequest],
    ) -> Result<Vec<Vec<TokenEvent>>> {
        let _ = (slots, pages, depths, samplings);
        bail!("rank runtime does not support batched MTP verify")
    }
}

type SensitiveReply<T> = mpsc::Sender<Result<Zeroizing<Option<T>>>>;

fn reply_sensitive<T: Zeroize>(sender: SensitiveReply<T>, result: Result<T>) {
    let _ = sender.send(result.map(|value| Zeroizing::new(Some(value))));
}

enum Command {
    PrefillBatch {
        prompts: Arc<[PrefillSequence]>,
        done: mpsc::Sender<Result<()>>,
    },
    Prefill {
        slot: GdpSlotHandle,
        pages: KvPageWindow,
        tokens: Arc<Zeroizing<Vec<u32>>>,
        overrides: Arc<[VisionEmbeddingOverride]>,
        emit_logits: bool,
        done: mpsc::Sender<Result<()>>,
    },
    PrepareVision {
        images: Vec<ImageInput>,
        done: mpsc::Sender<Result<Vec<VisionPatchBatch>>>,
    },
    VisionEncode {
        patches: VisionPatchBatch,
        done: mpsc::Sender<Result<Zeroizing<Vec<u16>>>>,
    },
    ScrubVision {
        done: mpsc::Sender<Result<()>>,
    },
    Advance {
        slot: GdpSlotHandle,
        page: KvPageHandle,
        token: u32,
        reprime: bool,
        done: mpsc::Sender<Result<()>>,
    },
    Sample {
        slot: GdpSlotHandle,
        done: SensitiveReply<TokenEvent>,
    },
    SampleWith {
        slot: GdpSlotHandle,
        request: SamplingRequest,
        done: SensitiveReply<TokenEvent>,
    },
    Partial {
        slot: GdpSlotHandle,
        done: mpsc::Sender<Result<DcpPartial>>,
    },
    PartialWith {
        slot: GdpSlotHandle,
        request: SamplingRequest,
        done: mpsc::Sender<Result<DcpPartial>>,
    },
    Mtp {
        slot: GdpSlotHandle,
        pages: Vec<KvPageHandle>,
        depth: u8,
        done: SensitiveReply<Vec<TokenEvent>>,
    },
    MtpWith {
        slot: GdpSlotHandle,
        pages: KvPageWindow,
        depth: u8,
        request: SamplingRequest,
        done: SensitiveReply<Vec<TokenEvent>>,
    },
    Combine {
        partials: Vec<DcpPartial>,
        done: mpsc::Sender<Result<DcpPartial>>,
    },
    CombineWith {
        slot: GdpSlotHandle,
        partials: Vec<DcpPartial>,
        request: SamplingRequest,
        done: mpsc::Sender<Result<DcpPartial>>,
    },
    Commit {
        slot: GdpSlotHandle,
        token: u32,
        logprob: f32,
        done: mpsc::Sender<Result<()>>,
    },
    Checkpoint {
        slot: GdpSlotHandle,
        done: mpsc::Sender<Result<RankSnapshot>>,
    },
    Snapshot {
        slot: GdpSlotHandle,
        done: SensitiveReply<Vec<u8>>,
    },
    Restore {
        slot: GdpSlotHandle,
        pages: Vec<KvPageHandle>,
        snapshot: SharedRankSnapshot,
        done: mpsc::Sender<Result<()>>,
    },
    Verify {
        slot: GdpSlotHandle,
        pages: Vec<KvPageHandle>,
        snapshot: SharedRankSnapshot,
        done: mpsc::Sender<Result<()>>,
    },
    Scrub {
        slot: GdpSlotHandle,
        done: mpsc::Sender<Result<()>>,
    },
    ScrubBatch {
        slots: Vec<GdpSlotHandle>,
        done: mpsc::Sender<Result<()>>,
    },
    Bind {
        table: Arc<FlashTensorTable>,
        group: TensorGroup,
        done: mpsc::Sender<Result<()>>,
    },
    Limits {
        done: mpsc::Sender<Result<L2DeviceLimits>>,
    },
    SetL2Cap {
        persisting_cap_bytes: u64,
        done: mpsc::Sender<Result<()>>,
    },
    BindPeerIpc {
        peer_input: usize,
        peer_output: usize,
        peer_doorbell: usize,
        local_doorbell: usize,
        done: mpsc::Sender<Result<()>>,
    },
    ExportPeerIpc {
        done: mpsc::Sender<Result<Flash422bIpcExport>>,
    },
    OpenPeerIpc {
        peer_export: Flash422bIpcExport,
        done: mpsc::Sender<Result<()>>,
    },
    SetGreenCtxSplit {
        decode_sm_count: u32,
        prefill_sm_count: u32,
        done: mpsc::Sender<Result<()>>,
    },
    SupportsDecodeBatch {
        done: mpsc::Sender<Result<bool>>,
    },
    SupportsDecodeBatchSampled {
        done: mpsc::Sender<Result<bool>>,
    },
    SupportsMtpBatch {
        done: mpsc::Sender<Result<bool>>,
    },
    RestoreResident {
        slot: GdpSlotHandle,
        pages: Vec<KvPageHandle>,
        snapshot: SharedRankSnapshot,
        done: mpsc::Sender<Result<()>>,
    },
    SupportsRestoreResident {
        done: mpsc::Sender<Result<bool>>,
    },
    SupportsVerifyDrafts {
        done: mpsc::Sender<Result<bool>>,
    },
    SupportsVerifyDraftsBatch {
        done: mpsc::Sender<Result<bool>>,
    },
    VerifyDraftsBatchWith {
        slots: Vec<GdpSlotHandle>,
        pages: Vec<Vec<KvPageHandle>>,
        drafts: Arc<Zeroizing<Vec<Vec<u32>>>>,
        samplings: Vec<SamplingRequest>,
        done: SensitiveReply<Vec<Vec<TokenEvent>>>,
    },
    VerifyDraftsWith {
        slot: GdpSlotHandle,
        pages: Vec<KvPageHandle>,
        drafts: Arc<Zeroizing<Vec<u32>>>,
        request: SamplingRequest,
        done: SensitiveReply<Vec<TokenEvent>>,
    },
    DecodeBatch {
        slots: Vec<GdpSlotHandle>,
        pages: Vec<KvPageHandle>,
        tokens: Arc<Zeroizing<Vec<u32>>>,
        done: SensitiveReply<Vec<TokenEvent>>,
    },
    DecodeBatchSampled {
        slots: Vec<GdpSlotHandle>,
        pages: Vec<KvPageHandle>,
        tokens: Arc<Zeroizing<Vec<u32>>>,
        samplings: Vec<SamplingRequest>,
        done: SensitiveReply<Vec<TokenEvent>>,
    },
    MtpBatchWith {
        slots: Vec<GdpSlotHandle>,
        pages: Vec<KvPageWindow>,
        depths: Vec<u8>,
        samplings: Vec<SamplingRequest>,
        done: SensitiveReply<Vec<Vec<TokenEvent>>>,
    },
    Shutdown {
        done: mpsc::Sender<Result<()>>,
    },
}

type WorkerSpawn = (
    mpsc::Sender<Command>,
    mpsc::Receiver<Result<DeviceInfo>>,
    JoinHandle<()>,
);

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|error| error.into_inner())
}

pub const WORKER_SPIN_BUDGET: Duration = Duration::from_micros(50);

fn recv_command_adaptive(receiver: &mpsc::Receiver<Command>) -> Option<Command> {
    match receiver.try_recv() {
        Ok(cmd) => return Some(cmd),
        Err(mpsc::TryRecvError::Disconnected) => return None,
        Err(mpsc::TryRecvError::Empty) => {}
    }
    let deadline = Instant::now() + WORKER_SPIN_BUDGET;
    loop {
        std::hint::spin_loop();
        match receiver.try_recv() {
            Ok(cmd) => return Some(cmd),
            Err(mpsc::TryRecvError::Disconnected) => return None,
            Err(mpsc::TryRecvError::Empty) => {
                if Instant::now() >= deadline {
                    return receiver.recv().ok();
                }
            }
        }
    }
}

fn receive<T>(receiver: mpsc::Receiver<Result<T>>, rank: usize) -> Result<T> {
    match receiver.recv_timeout(WORKER_TIMEOUT) {
        Ok(result) => result.map_err(|error| anyhow::anyhow!("rank {rank} failed: {error:#}")),
        Err(error) => bail!("rank {rank} response timed out: {error}"),
    }
}

fn combine<T>(first: Result<T>, second: Result<T>) -> Result<[T; 2]> {
    match (first, second) {
        (Ok(first), Ok(second)) => Ok([first, second]),
        (Err(error), Ok(_)) => Err(error),
        (Ok(_), Err(error)) => Err(error),
        (Err(first), Err(second)) => bail!("{first:#}; {second:#}"),
    }
}

struct RankedInner<R: RankRuntime> {
    prefill_limits: Option<PrefillBatchLimits>,
    senders: [mpsc::Sender<Command>; 2],
    joins: Mutex<[Option<JoinHandle<()>>; 2]>,
    infos: Mutex<[DeviceInfo; 2]>,
    owners: Mutex<Vec<BootAllocationOwner>>,
    decode_batch_supported: AtomicBool,
    decode_batch_sampled_supported: AtomicBool,
    mtp_batch_supported: AtomicBool,
    restore_resident_supported: AtomicBool,
    verify_drafts_supported: AtomicBool,
    verify_drafts_batch_supported: AtomicBool,
    closed: AtomicBool,
    marker: PhantomData<fn() -> R>,
}

impl<R: RankRuntime> RankedInner<R> {
    fn send_pair(&self, commands: [Command; 2]) -> Result<()> {
        let mut commands = commands.into_iter();
        let first = commands.next().expect("two commands");
        let second = commands.next().expect("two commands");
        let first_result = self.senders[0].send(first);
        let second_result = self.senders[1].send(second);
        match (first_result, second_result) {
            (Ok(()), Ok(())) => Ok(()),
            (Err(error), Ok(())) => bail!("rank 0 dispatch failed: {error}"),
            (Ok(()), Err(error)) => bail!("rank 1 dispatch failed: {error}"),
            (Err(first), Err(second)) => {
                bail!("rank 0 dispatch failed: {first}; rank 1 dispatch failed: {second}")
            }
        }
    }

    fn pair<T>(&self, command: impl Fn(usize, mpsc::Sender<Result<T>>) -> Command) -> Result<[T; 2]>
    where
        T: Send + 'static,
    {
        let (first_sender, first_receiver) = mpsc::channel();
        let (second_sender, second_receiver) = mpsc::channel();
        self.send_pair([command(0, first_sender), command(1, second_sender)])?;
        let first = receive(first_receiver, 0);
        let second = receive(second_receiver, 1);
        combine(first, second)
    }

    fn sensitive_pair<T: Send + Zeroize + 'static>(
        &self,
        command: impl Fn(usize, SensitiveReply<T>) -> Command,
    ) -> Result<[T; 2]> {
        Ok(self
            .pair(command)?
            .map(|mut reply| reply.take().expect("successful rank reply")))
    }

    fn prefill(
        &self,
        slots: [GdpSlotHandle; 2],
        pages: [&[KvPageHandle]; 2],
        tokens: &[u32],
        overrides: &[VisionEmbeddingOverride],
        emit_logits: bool,
    ) -> Result<()> {
        let windows = [
            KvPageWindow::from_slice(pages[0])?,
            KvPageWindow::from_slice(pages[1])?,
        ];
        self.prefill_shared(slots, windows, tokens, overrides.to_vec(), emit_logits)
    }

    fn prefill_shared(
        &self,
        slots: [GdpSlotHandle; 2],
        pages: [KvPageWindow; 2],
        tokens: &[u32],
        overrides: Vec<VisionEmbeddingOverride>,
        emit_logits: bool,
    ) -> Result<()> {
        ensure!(pages[0].len() == pages[1].len(), "unequal prefill windows");
        for (slot, window) in slots.into_iter().zip(&pages) {
            window.ids_for(slot)?;
        }
        let tokens = Arc::new(Zeroizing::new(tokens.to_vec()));
        let overrides = Arc::<[VisionEmbeddingOverride]>::from(overrides);
        self.pair(|rank, done| Command::Prefill {
            slot: slots[rank],
            pages: pages[rank].clone(),
            tokens: Arc::clone(&tokens),
            overrides: Arc::clone(&overrides),
            emit_logits,
            done,
        })
        .map(|_| ())
    }

    fn prepare_vision(&self, images: Vec<ImageInput>) -> Result<Vec<VisionPatchBatch>> {
        let (done, receiver) = mpsc::channel();
        self.senders[0]
            .send(Command::PrepareVision { images, done })
            .map_err(|error| anyhow::anyhow!("rank 0 vision dispatch failed: {error}"))?;
        receive(receiver, 0)
    }

    fn vision_encode(&self, patches: &VisionPatchBatch) -> Result<[Zeroizing<Vec<u16>>; 2]> {
        self.pair(|_, done| Command::VisionEncode {
            patches: patches.clone(),
            done,
        })
    }

    fn scrub_vision(&self) -> Result<()> {
        self.pair(|_, done| Command::ScrubVision { done })
            .map(|_| ())
    }

    fn advance(
        &self,
        slots: [GdpSlotHandle; 2],
        pages: [KvPageHandle; 2],
        token: u32,
        reprime: bool,
    ) -> Result<()> {
        self.pair(|rank, done| Command::Advance {
            slot: slots[rank],
            page: pages[rank],
            token,
            reprime,
            done,
        })
        .map(|_| ())
    }

    fn snapshot(&self, slots: [GdpSlotHandle; 2]) -> Result<[Vec<u8>; 2]> {
        self.sensitive_pair(|rank, done| Command::Snapshot {
            slot: slots[rank],
            done,
        })
    }

    fn restore(
        &self,
        slots: [GdpSlotHandle; 2],
        pages: [&[KvPageHandle]; 2],
        snapshots: &[Vec<u8>; 2],
    ) -> Result<()> {
        let shared = shared_snapshots(snapshots);
        self.restore_shared(slots, pages, &shared)
    }

    fn restore_shared(
        &self,
        slots: [GdpSlotHandle; 2],
        pages: [&[KvPageHandle]; 2],
        snapshots: &[SharedRankSnapshot; 2],
    ) -> Result<()> {
        self.pair(|rank, done| Command::Restore {
            slot: slots[rank],
            pages: pages[rank].to_vec(),
            snapshot: Arc::clone(&snapshots[rank]),
            done,
        })
        .map(|_| ())
    }

    fn verify(
        &self,
        slots: [GdpSlotHandle; 2],
        pages: [&[KvPageHandle]; 2],
        snapshots: &[Vec<u8>; 2],
    ) -> Result<()> {
        let shared = shared_snapshots(snapshots);
        self.verify_shared(slots, pages, &shared)
    }

    fn verify_shared(
        &self,
        slots: [GdpSlotHandle; 2],
        pages: [&[KvPageHandle]; 2],
        snapshots: &[SharedRankSnapshot; 2],
    ) -> Result<()> {
        self.pair(|rank, done| Command::Verify {
            slot: slots[rank],
            pages: pages[rank].to_vec(),
            snapshot: Arc::clone(&snapshots[rank]),
            done,
        })
        .map(|_| ())
    }

    fn restore_and_verify(
        &self,
        slots: [GdpSlotHandle; 2],
        pages: [&[KvPageHandle]; 2],
        snapshots: &[Vec<u8>; 2],
    ) -> Result<()> {
        let shared = shared_snapshots(snapshots);
        self.restore_shared(slots, pages, &shared)?;
        self.verify_shared(slots, pages, &shared)
    }

    fn sample(&self, slots: [GdpSlotHandle; 2]) -> Result<[TokenEvent; 2]> {
        self.sensitive_pair(|rank, done| Command::Sample {
            slot: slots[rank],
            done,
        })
    }

    fn sample_with(
        &self,
        slots: [GdpSlotHandle; 2],
        request: &SamplingRequest,
    ) -> Result<[TokenEvent; 2]> {
        self.sensitive_pair(|rank, done| Command::SampleWith {
            slot: slots[rank],
            request: request.clone(),
            done,
        })
    }

    fn partial(&self, slots: [GdpSlotHandle; 2]) -> Result<[DcpPartial; 2]> {
        self.pair(|rank, done| Command::Partial {
            slot: slots[rank],
            done,
        })
    }

    fn partial_with(
        &self,
        slots: [GdpSlotHandle; 2],
        request: &SamplingRequest,
    ) -> Result<[DcpPartial; 2]> {
        self.pair(|rank, done| Command::PartialWith {
            slot: slots[rank],
            request: request.clone(),
            done,
        })
    }

    fn mtp(
        &self,
        slots: [GdpSlotHandle; 2],
        pages: [&[KvPageHandle]; 2],
        depth: u8,
    ) -> Result<[Vec<TokenEvent>; 2]> {
        self.sensitive_pair(|rank, done| Command::Mtp {
            slot: slots[rank],
            pages: pages[rank].to_vec(),
            depth,
            done,
        })
    }

    fn mtp_with(
        &self,
        slots: [GdpSlotHandle; 2],
        pages: [&[KvPageHandle]; 2],
        depth: u8,
        request: &SamplingRequest,
    ) -> Result<[Vec<TokenEvent>; 2]> {
        self.mtp_windows(
            slots,
            [
                KvPageWindow::from_slice(pages[0])?,
                KvPageWindow::from_slice(pages[1])?,
            ],
            depth,
            request,
        )
    }

    fn mtp_windows(
        &self,
        slots: [GdpSlotHandle; 2],
        windows: [KvPageWindow; 2],
        depth: u8,
        request: &SamplingRequest,
    ) -> Result<[Vec<TokenEvent>; 2]> {
        ensure!(windows[0].len() == windows[1].len(), "unequal MTP windows");
        for (slot, window) in slots.into_iter().zip(&windows) {
            window.ids_for(slot)?;
        }
        self.sensitive_pair(|rank, done| Command::MtpWith {
            slot: slots[rank],
            pages: windows[rank].clone(),
            depth,
            request: request.clone(),
            done,
        })
    }

    fn combine_dcp(
        &self,
        slots: [GdpSlotHandle; 2],
        partials: &[DcpPartial],
    ) -> Result<DcpPartial> {
        let combined = self.pair(|_, done| Command::Combine {
            partials: partials.to_vec(),
            done,
        })?;
        ensure!(
            combined[0].topk_indices == combined[1].topk_indices,
            "ranked DCP combine token mismatch"
        );
        let token = *combined[0]
            .topk_indices
            .first()
            .ok_or_else(|| anyhow::anyhow!("DCP combine returned no token"))?;
        let logprob = *combined[0]
            .topk_scores
            .first()
            .ok_or_else(|| anyhow::anyhow!("DCP combine returned no logprob"))?;
        ensure!(logprob.is_finite(), "invalid combined DCP logprob");
        self.pair(|rank, done| Command::Commit {
            slot: slots[rank],
            token,
            logprob,
            done,
        })?;
        Ok(combined[0].clone())
    }

    fn combine_dcp_with(
        &self,
        slots: [GdpSlotHandle; 2],
        partials: &[DcpPartial],
        request: &SamplingRequest,
    ) -> Result<DcpPartial> {
        let combined = self.pair(|rank, done| Command::CombineWith {
            slot: slots[rank],
            partials: partials.to_vec(),
            request: request.clone(),
            done,
        })?;
        ensure!(
            combined[0].topk_indices == combined[1].topk_indices
                && combined[0].topk_scores == combined[1].topk_scores,
            "ranked configured DCP combine mismatch"
        );
        if !R::COMMITS_DCP_COMBINE {
            let token = *combined[0]
                .topk_indices
                .first()
                .ok_or_else(|| anyhow::anyhow!("DCP combine returned no token"))?;
            let logprob = *combined[0]
                .topk_scores
                .first()
                .ok_or_else(|| anyhow::anyhow!("DCP combine returned no logprob"))?;
            ensure!(logprob.is_finite(), "invalid combined DCP logprob");
            self.pair(|rank, done| Command::Commit {
                slot: slots[rank],
                token,
                logprob,
                done,
            })?;
        }
        Ok(combined[0].clone())
    }

    fn scrub(&self, slots: [GdpSlotHandle; 2]) -> Result<()> {
        self.pair(|rank, done| Command::Scrub {
            slot: slots[rank],
            done,
        })
        .map(|_| ())
    }

    fn bind(&self, group: TensorGroup, tables: [Arc<FlashTensorTable>; 2]) -> Result<()> {
        self.pair(|rank, done| Command::Bind {
            table: tables[rank].clone(),
            group,
            done,
        })
        .map(|_| ())
    }

    fn shutdown(&self) -> Result<()> {
        if self.closed.swap(true, Ordering::AcqRel) {
            return Ok(());
        }
        let responses = self.pair(|_, done| Command::Shutdown { done });
        let joins = {
            let mut guards = lock(&self.joins);
            [guards[0].take(), guards[1].take()]
        };
        let mut failures = Vec::new();
        if let Err(error) = responses {
            failures.push(format!("{error:#}"));
        }
        for (rank, join) in joins.into_iter().enumerate() {
            if let Some(join) = join
                && join.join().is_err()
            {
                failures.push(format!("rank {rank} worker panicked"));
            }
        }
        lock(&self.owners).clear();
        if failures.is_empty() {
            Ok(())
        } else {
            bail!(failures.join("; "))
        }
    }
}

impl<R: RankRuntime> Drop for RankedInner<R> {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}

pub struct RankedBackend<R: RankRuntime> {
    inner: Arc<RankedInner<R>>,
}

impl<R: RankRuntime> Clone for RankedBackend<R> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}

impl<R: RankRuntime> RankedBackend<R> {
    pub fn new(configs: [R::Config; 2]) -> Result<Self> {
        Self::with_submit_cores(configs, [None; 2])
    }

    pub fn with_submit_cores(configs: [R::Config; 2], cores: [Option<u32>; 2]) -> Result<Self> {
        let [first_config, second_config] = configs;
        let prefill_limits = R::prefill_limits(&first_config);
        ensure!(
            prefill_limits == R::prefill_limits(&second_config),
            "prefill limits disagree across ranks"
        );
        let first = Self::spawn(0, first_config, cores[0])?;
        let second = Self::spawn(1, second_config, cores[1])?;
        let inner = RankedInner {
            prefill_limits,
            senders: [first.0, second.0],
            joins: Mutex::new([Some(first.2), Some(second.2)]),
            infos: Mutex::new([DeviceInfo::default(), DeviceInfo::default()]),
            owners: Mutex::new(Vec::new()),
            decode_batch_supported: AtomicBool::new(false),
            decode_batch_sampled_supported: AtomicBool::new(false),
            mtp_batch_supported: AtomicBool::new(false),
            restore_resident_supported: AtomicBool::new(false),
            verify_drafts_supported: AtomicBool::new(false),
            verify_drafts_batch_supported: AtomicBool::new(false),
            closed: AtomicBool::new(false),
            marker: PhantomData,
        };
        let first_info = receive(first.1, 0);
        let second_info = receive(second.1, 1);
        match combine(first_info, second_info) {
            Ok(infos) => {
                *lock(&inner.infos) = infos;
                if let Ok([first_ok, second_ok]) =
                    inner.pair(|_, done| Command::SupportsDecodeBatch { done })
                {
                    inner
                        .decode_batch_supported
                        .store(first_ok && second_ok, Ordering::Release);
                }
                if let Ok([first_ok, second_ok]) =
                    inner.pair(|_, done| Command::SupportsDecodeBatchSampled { done })
                {
                    inner
                        .decode_batch_sampled_supported
                        .store(first_ok && second_ok, Ordering::Release);
                }
                if let Ok([first_ok, second_ok]) =
                    inner.pair(|_, done| Command::SupportsMtpBatch { done })
                {
                    inner
                        .mtp_batch_supported
                        .store(first_ok && second_ok, Ordering::Release);
                }
                if let Ok([first_ok, second_ok]) =
                    inner.pair(|_, done| Command::SupportsRestoreResident { done })
                {
                    inner
                        .restore_resident_supported
                        .store(first_ok && second_ok, Ordering::Release);
                }
                if let Ok([first_ok, second_ok]) =
                    inner.pair(|_, done| Command::SupportsVerifyDrafts { done })
                {
                    inner
                        .verify_drafts_supported
                        .store(first_ok && second_ok, Ordering::Release);
                }
                if let Ok([first_ok, second_ok]) =
                    inner.pair(|_, done| Command::SupportsVerifyDraftsBatch { done })
                {
                    inner
                        .verify_drafts_batch_supported
                        .store(first_ok && second_ok, Ordering::Release);
                }
                Ok(Self {
                    inner: Arc::new(inner),
                })
            }
            Err(error) => {
                let cleanup = inner.shutdown();
                match cleanup {
                    Ok(()) => Err(error),
                    Err(cleanup) => bail!("{error:#}; worker cleanup failed: {cleanup:#}"),
                }
            }
        }
    }

    fn spawn(rank_index: usize, config: R::Config, core: Option<u32>) -> Result<WorkerSpawn> {
        let (command_sender, command_receiver) = mpsc::channel();
        let (init_sender, init_receiver) = mpsc::channel();
        let join = thread::Builder::new()
            .name(format!("flash422b-r{rank_index}"))
            .spawn(move || {
                if let Some(core) = core
                    && !crate::host_runtime::pin_current_thread(core)
                {
                    eprintln!(
                        "rank {rank_index} could not pin CPU {core}, retaining inherited affinity"
                    );
                }
                let mut runtime = match R::create(config) {
                    Ok(runtime) => runtime,
                    Err(error) => {
                        let _ = init_sender.send(Err(error));
                        return;
                    }
                };
                if init_sender.send(Ok(runtime.device_info())).is_err() {
                    return;
                }
                while let Some(command) = recv_command_adaptive(&command_receiver) {
                    let shutdown = matches!(command, Command::Shutdown { .. });
                    match command {
                        Command::PrefillBatch { prompts, done } => {
                            let _ = done.send(RankRuntime::prefill_batch(&mut runtime, &prompts));
                        }
                        Command::Prefill {
                            slot,
                            pages,
                            tokens,
                            overrides,
                            emit_logits,
                            done,
                        } => {
                            let _ = done.send(RankRuntime::prefill_window(
                                &mut runtime,
                                slot,
                                &pages,
                                &tokens,
                                &overrides,
                                emit_logits,
                            ));
                        }
                        Command::PrepareVision { images, done } => {
                            let _ = done.send(RankRuntime::prepare_vision(&mut runtime, images));
                        }
                        Command::VisionEncode { patches, done } => {
                            let mut output = Zeroizing::new(vec![
                                0;
                                patches
                                    .embedding_count()
                                    .saturating_mul(HIDDEN)
                            ]);
                            let result =
                                RankRuntime::vision_encode(&mut runtime, &patches, &mut output);
                            let _ = done.send(result.map(|_| output));
                        }
                        Command::ScrubVision { done } => {
                            let _ = done.send(RankRuntime::scrub_vision(&mut runtime));
                        }
                        Command::Advance {
                            slot,
                            page,
                            token,
                            reprime,
                            done,
                        } => {
                            let _ = done.send(if reprime {
                                runtime.advance_with_draft(slot, page, token)
                            } else {
                                runtime.advance_token(slot, page, token)
                            });
                        }
                        Command::Sample { slot, done } => {
                            reply_sensitive(done, runtime.sample_current_logits(slot));
                        }
                        Command::SampleWith {
                            slot,
                            request,
                            done,
                        } => {
                            reply_sensitive(
                                done,
                                runtime.sample_current_logits_with(slot, &request),
                            );
                        }
                        Command::Partial { slot, done } => {
                            let _ = done.send(runtime.sample_current_partial(slot));
                        }
                        Command::PartialWith {
                            slot,
                            request,
                            done,
                        } => {
                            let _ = done.send(runtime.sample_current_partial_with(slot, &request));
                        }
                        Command::Mtp {
                            slot,
                            pages,
                            depth,
                            done,
                        } => {
                            reply_sensitive(
                                done,
                                runtime.mtp_draft_and_verify(slot, &pages, depth),
                            );
                        }
                        Command::MtpWith {
                            slot,
                            pages,
                            depth,
                            request,
                            done,
                        } => {
                            reply_sensitive(
                                done,
                                runtime.mtp_window(slot, &pages, depth, &request),
                            );
                        }
                        Command::Combine { partials, done } => {
                            let _ = done.send(runtime.dcp2_combine(&partials));
                        }
                        Command::CombineWith {
                            slot,
                            partials,
                            request,
                            done,
                        } => {
                            let _ = done.send(runtime.dcp2_combine_with(slot, &partials, &request));
                        }
                        Command::Commit {
                            slot,
                            token,
                            logprob,
                            done,
                        } => {
                            let _ = done.send(runtime.commit_current_partial(slot, token, logprob));
                        }
                        Command::Checkpoint { slot, done } => {
                            let _ = done.send(runtime.checkpoint_state(slot));
                        }
                        Command::Snapshot { slot, done } => {
                            reply_sensitive(done, RankRuntime::snapshot_state(&runtime, slot));
                        }
                        Command::Restore {
                            slot,
                            pages,
                            snapshot,
                            done,
                        } => {
                            let _ = done.send(RankRuntime::restore_state(
                                &mut runtime,
                                slot,
                                &pages,
                                &snapshot,
                            ));
                        }
                        Command::Verify {
                            slot,
                            pages,
                            snapshot,
                            done,
                        } => {
                            let _ = done
                                .send(RankRuntime::verify_state(&runtime, slot, &pages, &snapshot));
                        }
                        Command::Scrub { slot, done } => {
                            let _ = done.send(runtime.scrub_slot(slot));
                        }
                        Command::ScrubBatch { slots, done } => {
                            let _ = done.send(runtime.scrub_batch(&slots));
                        }
                        Command::Bind { table, group, done } => {
                            let _ = done.send(runtime.bind_table(&table, group));
                        }
                        Command::Limits { done } => {
                            let _ = done.send(runtime.l2_limits());
                        }
                        Command::SetL2Cap {
                            persisting_cap_bytes,
                            done,
                        } => {
                            let _ = done.send(runtime.set_l2_cap(persisting_cap_bytes));
                        }
                        Command::BindPeerIpc {
                            peer_input,
                            peer_output,
                            peer_doorbell,
                            local_doorbell,
                            done,
                        } => {
                            let _ = done.send(runtime.bind_peer_ipc(
                                peer_input,
                                peer_output,
                                peer_doorbell,
                                local_doorbell,
                            ));
                        }
                        Command::ExportPeerIpc { done } => {
                            let _ = done.send(runtime.export_peer_ipc());
                        }
                        Command::OpenPeerIpc { peer_export, done } => {
                            let _ = done.send(runtime.open_peer_ipc(&peer_export));
                        }
                        Command::SetGreenCtxSplit {
                            decode_sm_count,
                            prefill_sm_count,
                            done,
                        } => {
                            let _ = done.send(RankRuntime::set_green_ctx_split(
                                &mut runtime,
                                decode_sm_count,
                                prefill_sm_count,
                            ));
                        }
                        Command::SupportsDecodeBatch { done } => {
                            let _ = done.send(Ok(RankRuntime::supports_decode_batch(&runtime)));
                        }
                        Command::SupportsDecodeBatchSampled { done } => {
                            let _ =
                                done.send(Ok(RankRuntime::supports_decode_batch_sampled(&runtime)));
                        }
                        Command::SupportsMtpBatch { done } => {
                            let _ = done.send(Ok(RankRuntime::supports_mtp_batch(&runtime)));
                        }
                        Command::SupportsRestoreResident { done } => {
                            let _ = done.send(Ok(RankRuntime::supports_restore_resident(&runtime)));
                        }
                        Command::RestoreResident {
                            slot,
                            pages,
                            snapshot,
                            done,
                        } => {
                            let _ = done.send(RankRuntime::restore_state_resident(
                                &mut runtime,
                                slot,
                                &pages,
                                &snapshot,
                            ));
                        }
                        Command::SupportsVerifyDrafts { done } => {
                            let _ = done.send(Ok(RankRuntime::supports_verify_drafts(&runtime)));
                        }
                        Command::SupportsVerifyDraftsBatch { done } => {
                            let _ =
                                done.send(Ok(RankRuntime::supports_verify_drafts_batch(&runtime)));
                        }
                        Command::VerifyDraftsBatchWith {
                            slots,
                            pages,
                            drafts,
                            samplings,
                            done,
                        } => {
                            let page_refs: Vec<&[KvPageHandle]> =
                                pages.iter().map(Vec::as_slice).collect();
                            let draft_refs: Vec<&[u32]> =
                                drafts.iter().map(Vec::as_slice).collect();
                            reply_sensitive(
                                done,
                                RankRuntime::verify_drafts_batch_with(
                                    &mut runtime,
                                    &slots,
                                    &page_refs,
                                    &draft_refs,
                                    &samplings,
                                ),
                            );
                        }
                        Command::VerifyDraftsWith {
                            slot,
                            pages,
                            drafts,
                            request,
                            done,
                        } => {
                            reply_sensitive(
                                done,
                                RankRuntime::verify_drafts_with(
                                    &mut runtime,
                                    slot,
                                    &pages,
                                    &drafts,
                                    &request,
                                ),
                            );
                        }
                        Command::DecodeBatch {
                            slots,
                            pages,
                            tokens,
                            done,
                        } => {
                            reply_sensitive(done, runtime.decode_batch(&slots, &pages, &tokens));
                        }
                        Command::DecodeBatchSampled {
                            slots,
                            pages,
                            tokens,
                            samplings,
                            done,
                        } => {
                            reply_sensitive(
                                done,
                                runtime.decode_batch_sampled(&slots, &pages, &tokens, &samplings),
                            );
                        }
                        Command::MtpBatchWith {
                            slots,
                            pages,
                            depths,
                            samplings,
                            done,
                        } => {
                            reply_sensitive(
                                done,
                                runtime.mtp_batch_windows(&slots, &pages, &depths, &samplings),
                            );
                        }
                        Command::Shutdown { done } => {
                            let _ = done.send(runtime.close());
                        }
                    }
                    if shutdown {
                        break;
                    }
                }
            })?;
        Ok((command_sender, init_receiver, join))
    }

    pub fn retain_allocation(&self, owner: BootAllocationOwner) -> Result<()> {
        ensure!(
            !self.inner.closed.load(Ordering::Acquire),
            "cannot retain allocations after worker shutdown"
        );
        lock(&self.inner.owners).push(owner);
        Ok(())
    }

    pub fn shutdown(&self) -> Result<()> {
        self.inner.shutdown()
    }

    pub fn l2_limits(&self) -> Result<[L2DeviceLimits; 2]> {
        self.inner.pair(|_, done| Command::Limits { done })
    }

    pub fn set_l2_cap(&self, persisting_cap_bytes: u64) -> Result<()> {
        self.inner
            .pair(|_, done| Command::SetL2Cap {
                persisting_cap_bytes,
                done,
            })
            .map(|_| ())
    }

    pub fn bind_peer_ipc(&self, views: [(usize, usize, usize, usize); 2]) -> Result<()> {
        self.inner
            .pair(|rank, done| {
                let (peer_input, peer_output, peer_doorbell, local_doorbell) = views[rank];
                Command::BindPeerIpc {
                    peer_input,
                    peer_output,
                    peer_doorbell,
                    local_doorbell,
                    done,
                }
            })
            .map(|_| ())
    }

    pub fn export_peer_ipc(&self) -> Result<[Flash422bIpcExport; 2]> {
        self.inner.pair(|_, done| Command::ExportPeerIpc { done })
    }

    pub fn open_peer_ipc(&self, exports: [Flash422bIpcExport; 2]) -> Result<()> {
        self.inner
            .pair(|rank, done| Command::OpenPeerIpc {
                peer_export: exports[1 - rank],
                done,
            })
            .map(|_| ())
    }

    pub fn set_green_ctx_split(&self, decode_sm_count: u32, prefill_sm_count: u32) -> Result<()> {
        self.inner
            .pair(|_, done| Command::SetGreenCtxSplit {
                decode_sm_count,
                prefill_sm_count,
                done,
            })
            .map(|_| ())
    }

    pub fn bind_ranks(&self, group: TensorGroup, tables: [Arc<FlashTensorTable>; 2]) -> Result<()> {
        self.inner.bind(group, tables)
    }
}

impl<R: RankRuntime> ForwardBackend for RankedBackend<R> {
    fn prefill_chunk(
        &mut self,
        _slot: GdpSlotHandle,
        _pages: &[KvPageHandle],
        _tokens: &[u32],
    ) -> Result<()> {
        bail!("ranked backend requires paired prefill dispatch")
    }

    fn advance_token(
        &mut self,
        _slot: GdpSlotHandle,
        _page: KvPageHandle,
        _token: u32,
    ) -> Result<()> {
        bail!("ranked backend requires paired advance dispatch")
    }

    fn sample_current_logits(&mut self, _slot: GdpSlotHandle) -> Result<TokenEvent> {
        bail!("ranked backend requires paired sample dispatch")
    }

    fn sample_current_partial(&mut self, _slot: GdpSlotHandle) -> Result<DcpPartial> {
        bail!("ranked backend requires paired partial dispatch")
    }

    fn sample_current_partial_ranks_with(
        &mut self,
        slots: [GdpSlotHandle; 2],
        request: &SamplingRequest,
    ) -> Result<[DcpPartial; 2]> {
        self.inner.partial_with(slots, request)
    }

    fn checkpoint_ranks(
        &mut self,
        slots: [GdpSlotHandle; 2],
        position: u64,
        logits_pending: bool,
    ) -> Result<PhysicalCheckpoint> {
        let ranks = self.inner.pair(|rank, done| Command::Checkpoint {
            slot: slots[rank],
            done,
        })?;
        Ok(PhysicalCheckpoint::new_shared(
            position,
            logits_pending,
            ranks.map(Arc::new),
        ))
    }

    fn snapshot_ranks(&mut self, slots: [GdpSlotHandle; 2]) -> Result<[Vec<u8>; 2]> {
        self.inner.snapshot(slots)
    }

    fn restore_ranks(
        &mut self,
        slots: [GdpSlotHandle; 2],
        pages: [&[KvPageHandle]; 2],
        snapshots: &[Vec<u8>; 2],
    ) -> Result<()> {
        self.inner.restore(slots, pages, snapshots)
    }

    fn verify_restore_ranks(
        &self,
        slots: [GdpSlotHandle; 2],
        pages: [&[KvPageHandle]; 2],
        snapshots: &[Vec<u8>; 2],
    ) -> Result<()> {
        self.inner.verify(slots, pages, snapshots)
    }

    fn restore_and_verify_ranks(
        &mut self,
        slots: [GdpSlotHandle; 2],
        pages: [&[KvPageHandle]; 2],
        snapshots: &[Vec<u8>; 2],
    ) -> Result<()> {
        self.inner.restore_and_verify(slots, pages, snapshots)
    }

    fn restore_shared_ranks(
        &mut self,
        slots: [GdpSlotHandle; 2],
        pages: [&[KvPageHandle]; 2],
        snapshots: &[SharedRankSnapshot; 2],
    ) -> Result<()> {
        self.inner.restore_shared(slots, pages, snapshots)
    }

    fn restore_and_verify_shared_ranks(
        &mut self,
        slots: [GdpSlotHandle; 2],
        pages: [&[KvPageHandle]; 2],
        snapshots: &[SharedRankSnapshot; 2],
    ) -> Result<()> {
        self.inner.restore_shared(slots, pages, snapshots)?;
        self.inner.verify_shared(slots, pages, snapshots)
    }

    fn prefill_ranks(
        &mut self,
        slots: [GdpSlotHandle; 2],
        pages: [&[KvPageHandle]; 2],
        tokens: &[u32],
    ) -> Result<()> {
        self.inner.prefill(slots, pages, tokens, &[], true)
    }

    fn prefill_ranks_with_overrides(
        &mut self,
        slots: [GdpSlotHandle; 2],
        pages: [&[KvPageHandle]; 2],
        tokens: &[u32],
        overrides: &[VisionEmbeddingOverride],
    ) -> Result<()> {
        self.inner.prefill(slots, pages, tokens, overrides, true)
    }

    fn prefill_ranks_with_overrides_logits(
        &mut self,
        slots: [GdpSlotHandle; 2],
        pages: [&[KvPageHandle]; 2],
        tokens: &[u32],
        overrides: &[VisionEmbeddingOverride],
        emit_logits: bool,
    ) -> Result<()> {
        self.inner
            .prefill(slots, pages, tokens, overrides, emit_logits)
    }

    fn prefill_batch_limits(&self) -> Option<PrefillBatchLimits> {
        self.inner.prefill_limits
    }

    fn prefill_batch_ranks(&mut self, prompts: Arc<[PrefillSequence]>) -> Result<()> {
        let Some(limits) = self.inner.prefill_limits else {
            bail!("ranked backend does not support grouped prefill")
        };
        limits.validate(&prompts)?;
        self.inner
            .pair(|_, done| Command::PrefillBatch {
                prompts: Arc::clone(&prompts),
                done,
            })
            .map(|_| ())
    }

    fn prefill_ranks_shared(
        &mut self,
        slots: [GdpSlotHandle; 2],
        pages: [KvPageWindow; 2],
        tokens: &[u32],
        overrides: Vec<VisionEmbeddingOverride>,
        emit_logits: bool,
    ) -> Result<()> {
        self.inner
            .prefill_shared(slots, pages, tokens, overrides, emit_logits)
    }

    fn prepare_vision(&mut self, images: Vec<ImageInput>) -> Result<Vec<VisionPatchBatch>> {
        self.inner.prepare_vision(images)
    }

    fn vision_encode_ranks(
        &mut self,
        patches: &VisionPatchBatch,
    ) -> Result<[Zeroizing<Vec<u16>>; 2]> {
        self.inner.vision_encode(patches)
    }

    fn scrub_vision_ranks(&mut self) -> Result<()> {
        self.inner.scrub_vision()
    }

    fn advance_ranks(
        &mut self,
        slots: [GdpSlotHandle; 2],
        pages: [KvPageHandle; 2],
        token: u32,
    ) -> Result<()> {
        self.inner.advance(slots, pages, token, false)
    }

    fn supports_draft_restart(&self) -> bool {
        R::SUPPORTS_DRAFT_RESTART
    }

    fn advance_with_draft_ranks(
        &mut self,
        slots: [GdpSlotHandle; 2],
        pages: [KvPageHandle; 2],
        token: u32,
    ) -> Result<()> {
        self.inner.advance(slots, pages, token, true)
    }

    fn sample_current_ranks(&mut self, slots: [GdpSlotHandle; 2]) -> Result<[TokenEvent; 2]> {
        self.inner.sample(slots)
    }

    fn sample_current_ranks_with(
        &mut self,
        slots: [GdpSlotHandle; 2],
        request: &SamplingRequest,
    ) -> Result<[TokenEvent; 2]> {
        self.inner.sample_with(slots, request)
    }

    fn sample_current_partial_ranks(
        &mut self,
        slots: [GdpSlotHandle; 2],
    ) -> Result<[DcpPartial; 2]> {
        self.inner.partial(slots)
    }

    fn supports_configured_mtp(&self) -> bool {
        R::SUPPORTS_CONFIGURED_MTP
    }

    fn mtp_draft_and_verify(
        &mut self,
        _slot: GdpSlotHandle,
        _pages: &[KvPageHandle],
        _depth: u8,
    ) -> Result<Vec<TokenEvent>> {
        bail!("ranked backend requires paired MTP dispatch")
    }

    fn mtp_draft_and_verify_ranks(
        &mut self,
        slots: [GdpSlotHandle; 2],
        pages: [&[KvPageHandle]; 2],
        depth: u8,
    ) -> Result<[Vec<TokenEvent>; 2]> {
        self.inner.mtp(slots, pages, depth)
    }

    fn mtp_draft_and_verify_ranks_with(
        &mut self,
        slots: [GdpSlotHandle; 2],
        pages: [&[KvPageHandle]; 2],
        depth: u8,
        request: &SamplingRequest,
    ) -> Result<[Vec<TokenEvent>; 2]> {
        self.inner.mtp_with(slots, pages, depth, request)
    }

    fn mtp_draft_and_verify_ranks_shared(
        &mut self,
        slots: [GdpSlotHandle; 2],
        pages: [&Arc<[KvPageHandle]>; 2],
        page_len: usize,
        depth: u8,
        request: &SamplingRequest,
    ) -> Result<[Vec<TokenEvent>; 2]> {
        self.mtp_ranks_windows(
            slots,
            [
                KvPageWindow::new(pages[0], page_len)?,
                KvPageWindow::new(pages[1], page_len)?,
            ],
            depth,
            request,
        )
    }

    fn mtp_ranks_windows(
        &mut self,
        slots: [GdpSlotHandle; 2],
        windows: [KvPageWindow; 2],
        depth: u8,
        request: &SamplingRequest,
    ) -> Result<[Vec<TokenEvent>; 2]> {
        self.inner.mtp_windows(slots, windows, depth, request)
    }

    fn dcp2_combine(&mut self, _partials: &[DcpPartial]) -> Result<DcpPartial> {
        bail!("ranked backend requires paired DCP combine dispatch")
    }

    fn dcp2_combine_ranks(
        &mut self,
        slots: [GdpSlotHandle; 2],
        partials: &[DcpPartial],
    ) -> Result<DcpPartial> {
        self.inner.combine_dcp(slots, partials)
    }

    fn dcp2_combine_ranks_with(
        &mut self,
        slots: [GdpSlotHandle; 2],
        partials: &[DcpPartial],
        request: &SamplingRequest,
    ) -> Result<DcpPartial> {
        self.inner.combine_dcp_with(slots, partials, request)
    }

    fn scrub_slot(&mut self, _slot: GdpSlotHandle) -> Result<()> {
        bail!("ranked backend requires paired scrub dispatch")
    }

    fn scrub_ranks(&mut self, slots: [GdpSlotHandle; 2]) -> Result<()> {
        self.inner.scrub(slots)
    }

    fn supports_scrub_batch(&self) -> bool {
        R::SUPPORTS_SCRUB_BATCH
    }

    fn scrub_batch_ranks(&mut self, slots: &[GdpSlotHandle]) -> Result<()> {
        ensure!(R::SUPPORTS_SCRUB_BATCH, "ranked batch scrub is unavailable");
        ensure!(
            !slots.is_empty() && slots.iter().all(|slot| slot.rank == 0),
            "expected rank-zero scrub handles"
        );
        self.inner
            .pair(|rank, done| Command::ScrubBatch {
                slots: slots
                    .iter()
                    .map(|slot| GdpSlotHandle {
                        rank: rank as u32,
                        ..*slot
                    })
                    .collect(),
                done,
            })
            .map(|_| ())
    }

    fn device_info(&self) -> DeviceInfo {
        lock(&self.inner.infos)[0].clone()
    }

    fn supports_decode_batch(&self) -> bool {
        self.inner.decode_batch_supported.load(Ordering::Acquire)
    }

    fn supports_decode_batch_sampled(&self) -> bool {
        self.inner
            .decode_batch_sampled_supported
            .load(Ordering::Acquire)
    }

    fn supports_mtp_batch(&self) -> bool {
        self.inner.mtp_batch_supported.load(Ordering::Acquire)
    }

    fn supports_restore_resident(&self) -> bool {
        self.inner
            .restore_resident_supported
            .load(Ordering::Acquire)
    }

    fn restore_resident_ranks(
        &mut self,
        slots: [GdpSlotHandle; 2],
        pages: [&[KvPageHandle]; 2],
        snapshots: &[Vec<u8>; 2],
    ) -> Result<()> {
        let shared = shared_snapshots(snapshots);
        self.restore_resident_shared_ranks(slots, pages, &shared)
    }

    fn restore_resident_shared_ranks(
        &mut self,
        slots: [GdpSlotHandle; 2],
        pages: [&[KvPageHandle]; 2],
        snapshots: &[SharedRankSnapshot; 2],
    ) -> Result<()> {
        self.inner
            .pair(|rank, done| Command::RestoreResident {
                slot: slots[rank],
                pages: pages[rank].to_vec(),
                snapshot: Arc::clone(&snapshots[rank]),
                done,
            })
            .map(|_| ())
    }

    fn supports_verify_drafts(&self) -> bool {
        self.inner.verify_drafts_supported.load(Ordering::Acquire)
    }

    fn supports_verify_drafts_batch(&self) -> bool {
        self.inner
            .verify_drafts_batch_supported
            .load(Ordering::Acquire)
    }

    fn verify_drafts_batch_ranks_with(
        &mut self,
        slots: [&[GdpSlotHandle]; 2],
        pages: [&[&[KvPageHandle]]; 2],
        drafts: &[&[u32]],
        samplings: &[SamplingRequest],
    ) -> Result<[Vec<Vec<TokenEvent>>; 2]> {
        let drafts = Arc::new(Zeroizing::new(
            drafts
                .iter()
                .map(|slice| slice.to_vec())
                .collect::<Vec<_>>(),
        ));
        self.inner
            .sensitive_pair(|rank, done| Command::VerifyDraftsBatchWith {
                slots: slots[rank].to_vec(),
                pages: pages[rank].iter().map(|slice| slice.to_vec()).collect(),
                drafts: Arc::clone(&drafts),
                samplings: samplings.to_vec(),
                done,
            })
    }

    fn verify_drafts_ranks_with(
        &mut self,
        slots: [GdpSlotHandle; 2],
        pages: [&[KvPageHandle]; 2],
        drafts: &[u32],
        request: &SamplingRequest,
    ) -> Result<[Vec<TokenEvent>; 2]> {
        let drafts = Arc::new(Zeroizing::new(drafts.to_vec()));
        self.inner
            .sensitive_pair(|rank, done| Command::VerifyDraftsWith {
                slot: slots[rank],
                pages: pages[rank].to_vec(),
                drafts: Arc::clone(&drafts),
                request: request.clone(),
                done,
            })
    }

    fn decode_batch_ranks(
        &mut self,
        slots: [&[GdpSlotHandle]; 2],
        pages: [&[KvPageHandle]; 2],
        tokens: &[u32],
    ) -> Result<[Vec<TokenEvent>; 2]> {
        let tokens = Arc::new(Zeroizing::new(tokens.to_vec()));
        self.inner
            .sensitive_pair(|rank, done| Command::DecodeBatch {
                slots: slots[rank].to_vec(),
                pages: pages[rank].to_vec(),
                tokens: Arc::clone(&tokens),
                done,
            })
    }

    fn decode_batch_sampled_ranks(
        &mut self,
        slots: [&[GdpSlotHandle]; 2],
        pages: [&[KvPageHandle]; 2],
        tokens: &[u32],
        samplings: &[SamplingRequest],
    ) -> Result<[Vec<TokenEvent>; 2]> {
        let tokens = Arc::new(Zeroizing::new(tokens.to_vec()));
        self.inner
            .sensitive_pair(|rank, done| Command::DecodeBatchSampled {
                slots: slots[rank].to_vec(),
                pages: pages[rank].to_vec(),
                tokens: Arc::clone(&tokens),
                samplings: samplings.to_vec(),
                done,
            })
    }

    fn mtp_batch_ranks_with(
        &mut self,
        slots: [&[GdpSlotHandle]; 2],
        pages: [&[&[KvPageHandle]]; 2],
        depths: &[u8],
        samplings: &[SamplingRequest],
    ) -> Result<[Vec<Vec<TokenEvent>>; 2]> {
        let windows = |rank: usize| {
            pages[rank]
                .iter()
                .map(|pages| KvPageWindow::from_slice(pages))
                .collect::<Result<Vec<_>>>()
        };
        self.mtp_batch_ranks_shared(slots, [&windows(0)?, &windows(1)?], depths, samplings)
    }

    fn mtp_batch_ranks_shared(
        &mut self,
        slots: [&[GdpSlotHandle]; 2],
        pages: [&[KvPageWindow]; 2],
        depths: &[u8],
        samplings: &[SamplingRequest],
    ) -> Result<[Vec<Vec<TokenEvent>>; 2]> {
        ensure!(
            !depths.is_empty()
                && samplings.len() == depths.len()
                && slots.iter().all(|rank| rank.len() == depths.len())
                && pages.iter().all(|rank| rank.len() == depths.len())
                && pages[0]
                    .iter()
                    .zip(pages[1])
                    .all(|(a, b)| a.as_ref().len() == b.as_ref().len()),
            "invalid paired MTP batch shape"
        );
        for rank in 0..2 {
            for (&slot, window) in slots[rank].iter().zip(pages[rank]) {
                window.ids_for(slot)?;
            }
        }
        self.inner
            .sensitive_pair(|rank, done| Command::MtpBatchWith {
                slots: slots[rank].to_vec(),
                pages: pages[rank].to_vec(),
                depths: depths.to_vec(),
                samplings: samplings.to_vec(),
                done,
            })
    }

    fn set_green_ctx_split(&mut self, decode_sm_count: u32, prefill_sm_count: u32) -> Result<()> {
        RankedBackend::set_green_ctx_split(self, decode_sm_count, prefill_sm_count)
    }
}

impl<R: RankRuntime> BootGroupBinder for RankedBackend<R> {
    fn bind_group(&self, group: TensorGroup, bindings: &[BootTensorBinding]) -> Result<()> {
        let mut tables: [Option<Arc<FlashTensorTable>>; 2] = [None, None];
        for binding in bindings {
            for target in &binding.targets {
                ensure!(*target < 2, "tensor binding rank is outside the world");
                let index = *target as usize;
                ensure!(
                    tables[index].is_none(),
                    "duplicate tensor binding rank {target}"
                );
                let owner = if *target == binding.manifest.rank {
                    binding.owner.clone()
                } else {
                    R::mirror_owner(&binding.owner, *target)?
                };
                self.retain_allocation(owner.clone())?;
                ensure!(!owner.device_ptr().is_null(), "tensor binding base is null");
                ensure!(
                    u64::try_from(owner.byte_len())? >= binding.manifest.payload_byte_len,
                    "tensor binding allocation is too small"
                );
                let table = match group {
                    TensorGroup::Core => {
                        FlashTensorTable::bind_core(&binding.manifest, owner.device_ptr() as usize)?
                    }
                    TensorGroup::Mtp => {
                        FlashTensorTable::bind_mtp(&binding.manifest, owner.device_ptr() as usize)?
                    }
                    TensorGroup::Vision => FlashTensorTable::bind_vision(
                        &binding.manifest,
                        owner.device_ptr() as usize,
                    )?,
                };
                tables[index] = Some(Arc::new(table));
            }
        }
        let tables = match tables {
            [Some(first), Some(second)] => [first, second],
            _ => bail!("tensor binding did not cover both ranks"),
        };
        self.bind_ranks(group, tables)
    }
}

fn native_prefill_limits(
    config: &Flash422bRuntimeConfig,
    enabled: Option<&str>,
    threshold: Option<&str>,
) -> Option<PrefillBatchLimits> {
    if config.mode != ParallelMode::Tp2
        || config.hot_slots < 2
        || config.max_batch_tokens < 32
        || !matches!(enabled, None | Some("1"))
    {
        return None;
    }
    let expert_threshold = threshold.unwrap_or("64").parse::<usize>().ok()?;
    (1..=256)
        .contains(&expert_threshold)
        .then_some(PrefillBatchLimits {
            max_rows: (config.max_batch_tokens as usize).min(256),
            expert_threshold,
        })
}

impl RankRuntime for Flash422bRuntime {
    type Config = Flash422bRuntimeConfig;
    const SUPPORTS_CONFIGURED_MTP: bool = true;
    const COMMITS_DCP_COMBINE: bool = true;
    const SUPPORTS_SCRUB_BATCH: bool = true;
    const SUPPORTS_DRAFT_RESTART: bool = true;

    fn advance_with_draft(
        &mut self,
        slot: GdpSlotHandle,
        page: KvPageHandle,
        token: u32,
    ) -> Result<()> {
        self.advance_native(slot, page, token, true)
    }

    fn scrub_batch(&mut self, slots: &[GdpSlotHandle]) -> Result<()> {
        self.scrub_batch_native(slots)
    }

    fn prefill_limits(config: &Self::Config) -> Option<PrefillBatchLimits> {
        native_prefill_limits(
            config,
            std::env::var("FLASH422B_GROUPED_PREFILL").ok().as_deref(),
            std::env::var("FLASH422B_MOE_WGMMA_MIN_ROWS")
                .ok()
                .as_deref(),
        )
    }

    fn prefill_batch(&mut self, prompts: &[PrefillSequence]) -> Result<()> {
        self.prefill_batch_native(prompts)
    }

    fn checkpoint_state(&self, slot: GdpSlotHandle) -> Result<RankSnapshot> {
        RankSnapshot::read(self.snapshot_len(slot)?, |bytes| {
            self.read_snapshot_into(slot, bytes)
        })
    }

    fn create(config: Self::Config) -> Result<Self> {
        Flash422bRuntime::create(config)
    }

    fn bind_table(&mut self, table: &FlashTensorTable, group: TensorGroup) -> Result<()> {
        match group {
            TensorGroup::Core => self.bind_rank(table),
            TensorGroup::Mtp => self.bind_mtp(table),
            TensorGroup::Vision => self.bind_vision(table),
        }
    }

    fn prefill_chunk_with_overrides(
        &mut self,
        slot: GdpSlotHandle,
        pages: &[KvPageHandle],
        tokens: &[u32],
        overrides: &[VisionEmbeddingOverride],
    ) -> Result<()> {
        self.prefill_native(slot, pages, tokens, overrides)
    }

    fn prepare_vision(&mut self, images: Vec<ImageInput>) -> Result<Vec<VisionPatchBatch>> {
        Flash422bRuntime::prepare_vision(self, images)
    }

    fn vision_encode(&mut self, patches: &VisionPatchBatch, output: &mut [u16]) -> Result<()> {
        Flash422bRuntime::vision_encode(self, patches, output)
    }

    fn scrub_vision(&mut self) -> Result<()> {
        Flash422bRuntime::scrub_vision(self)
    }

    fn mirror_owner(owner: &BootAllocationOwner, target_rank: u32) -> Result<BootAllocationOwner> {
        #[cfg(feature = "cuda")]
        {
            ensure!(target_rank < 2, "invalid mirror rank {target_rank}");
            use crate::runtime_glue::CudaDmaSink;
            let sink = match owner {
                BootAllocationOwner::Import(import) => CudaDmaSink::mirror_keeper(
                    target_rank as i32,
                    import.device_ptr(),
                    import.byte_len(),
                )?,
                BootAllocationOwner::Sink(source) => CudaDmaSink::mirror_from(
                    target_rank as i32,
                    source.device_ptr(),
                    source.byte_len(),
                )?,
            };
            Ok(BootAllocationOwner::Sink(Arc::new(sink)))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (owner, target_rank);
            bail!("allocation mirroring requires the cuda feature")
        }
    }

    fn commit_current_partial(
        &mut self,
        slot: GdpSlotHandle,
        token: u32,
        logprob: f32,
    ) -> Result<()> {
        Flash422bRuntime::commit_current_partial(self, slot, token, logprob)
    }

    fn close(&mut self) -> Result<()> {
        self.close_in_place()
    }

    fn l2_limits(&self) -> Result<L2DeviceLimits> {
        Flash422bRuntime::l2_limits(self)
    }

    fn set_l2_cap(&mut self, persisting_cap_bytes: u64) -> Result<()> {
        Flash422bRuntime::set_l2_cap(self, persisting_cap_bytes)
    }

    fn bind_peer_ipc(
        &mut self,
        peer_input: usize,
        peer_output: usize,
        peer_doorbell: usize,
        local_doorbell: usize,
    ) -> Result<()> {
        Flash422bRuntime::bind_peer_ipc(
            self,
            peer_input,
            peer_output,
            peer_doorbell,
            local_doorbell,
        )
    }

    fn export_peer_ipc(&self) -> Result<Flash422bIpcExport> {
        Flash422bRuntime::export_peer_ipc(self)
    }

    fn open_peer_ipc(&mut self, peer_export: &Flash422bIpcExport) -> Result<()> {
        Flash422bRuntime::open_peer_ipc(self, peer_export)
    }

    fn set_green_ctx_split(&mut self, decode_sm_count: u32, prefill_sm_count: u32) -> Result<()> {
        Flash422bRuntime::set_green_ctx_split(self, decode_sm_count, prefill_sm_count)
    }

    fn prefill_with_logits(
        &mut self,
        slot: GdpSlotHandle,
        pages: &[KvPageHandle],
        tokens: &[u32],
        overrides: &[VisionEmbeddingOverride],
        emit_logits: bool,
    ) -> Result<()> {
        Flash422bRuntime::prefill_with_logits(self, slot, pages, tokens, overrides, emit_logits)
    }

    fn prefill_window(
        &mut self,
        slot: GdpSlotHandle,
        pages: &KvPageWindow,
        tokens: &[u32],
        overrides: &[VisionEmbeddingOverride],
        emit_logits: bool,
    ) -> Result<()> {
        self.prefill_native_rows(slot, pages, tokens, overrides, emit_logits)
    }

    fn mtp_window(
        &mut self,
        slot: GdpSlotHandle,
        pages: &KvPageWindow,
        depth: u8,
        sampling: &SamplingRequest,
    ) -> Result<Vec<TokenEvent>> {
        self.mtp_with_native(slot, pages, depth, Some(sampling))
    }

    fn mtp_batch_windows(
        &mut self,
        slots: &[GdpSlotHandle],
        pages: &[KvPageWindow],
        depths: &[u8],
        samplings: &[SamplingRequest],
    ) -> Result<Vec<Vec<TokenEvent>>> {
        self.mtp_batch_native(slots, pages, depths, samplings)
    }

    fn supports_decode_batch(&self) -> bool {
        self.parallel_mode() == crate::model_config::ParallelMode::Tp2
    }

    fn decode_batch(
        &mut self,
        slots: &[GdpSlotHandle],
        pages: &[KvPageHandle],
        tokens: &[u32],
    ) -> Result<Vec<TokenEvent>> {
        Flash422bRuntime::decode_batch(self, slots, pages, tokens)
    }

    fn supports_decode_batch_sampled(&self) -> bool {
        self.parallel_mode() == crate::model_config::ParallelMode::Tp2
    }

    fn decode_batch_sampled(
        &mut self,
        slots: &[GdpSlotHandle],
        pages: &[KvPageHandle],
        tokens: &[u32],
        samplings: &[SamplingRequest],
    ) -> Result<Vec<TokenEvent>> {
        Flash422bRuntime::decode_batch_sampled(self, slots, pages, tokens, samplings)
    }

    fn supports_mtp_batch(&self) -> bool {
        self.parallel_mode() == crate::model_config::ParallelMode::Tp2
    }

    fn mtp_batch_with(
        &mut self,
        slots: &[GdpSlotHandle],
        pages: &[&[KvPageHandle]],
        depths: &[u8],
        samplings: &[SamplingRequest],
    ) -> Result<Vec<Vec<TokenEvent>>> {
        Flash422bRuntime::mtp_batch_with(self, slots, pages, depths, samplings)
    }

    fn supports_restore_resident(&self) -> bool {
        self.parallel_mode() == crate::model_config::ParallelMode::Tp2
    }

    fn restore_state_resident(
        &mut self,
        slot: GdpSlotHandle,
        pages: &[KvPageHandle],
        snapshot: &[u8],
    ) -> Result<()> {
        Flash422bRuntime::restore_state_resident(self, slot, pages, snapshot)
    }

    fn supports_verify_drafts(&self) -> bool {
        self.parallel_mode() == crate::model_config::ParallelMode::Tp2
    }

    fn verify_drafts_with(
        &mut self,
        slot: GdpSlotHandle,
        pages: &[KvPageHandle],
        drafts: &[u32],
        request: &SamplingRequest,
    ) -> Result<Vec<TokenEvent>> {
        Flash422bRuntime::verify_drafts_with(self, slot, pages, drafts, request)
    }

    fn supports_verify_drafts_batch(&self) -> bool {
        self.parallel_mode() == crate::model_config::ParallelMode::Tp2
    }

    fn verify_drafts_batch_with(
        &mut self,
        slots: &[GdpSlotHandle],
        pages: &[&[KvPageHandle]],
        drafts: &[&[u32]],
        samplings: &[SamplingRequest],
    ) -> Result<Vec<Vec<TokenEvent>>> {
        Flash422bRuntime::verify_drafts_batch_with(self, slots, pages, drafts, samplings)
    }
}

pub type Flash422bRankedBackend = RankedBackend<Flash422bRuntime>;

#[test]
fn native_prompt_grouping_defaults_to_verified_tp2_shapes_and_respects_overrides() {
    let mut config = Flash422bRuntimeConfig::default();
    let native = PrefillBatchLimits {
        max_rows: 256,
        expert_threshold: 64,
    };
    assert_eq!(native_prefill_limits(&config, None, None), Some(native));
    assert_eq!(
        native_prefill_limits(&config, Some("1"), None),
        Some(native)
    );
    assert_eq!(native_prefill_limits(&config, Some("0"), None), None);
    assert_eq!(native_prefill_limits(&config, Some("disabled"), None), None);
    assert_eq!(native_prefill_limits(&config, None, Some("32bad")), None);
    assert_eq!(native_prefill_limits(&config, None, Some("0")), None);
    assert_eq!(native_prefill_limits(&config, None, Some("257")), None);
    config.max_batch_tokens = 129;
    assert_eq!(
        native_prefill_limits(&config, None, Some("48")),
        Some(PrefillBatchLimits {
            max_rows: 129,
            expert_threshold: 48
        })
    );
    config.mode = ParallelMode::Dcp2;
    assert_eq!(native_prefill_limits(&config, Some("1"), None), None);
    config.mode = ParallelMode::Tp2;
    config.hot_slots = 1;
    assert_eq!(native_prefill_limits(&config, None, None), None);
    config.hot_slots = 2;
    config.max_batch_tokens = 31;
    assert_eq!(native_prefill_limits(&config, None, None), None);
}

#[test]
fn sensitive_rank_reply_is_wiped_after_partial_dispatch_and_receiver_loss() {
    use std::sync::atomic::AtomicUsize;

    struct Secret(Arc<AtomicUsize>);
    impl zeroize::Zeroize for Secret {
        fn zeroize(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let erased = Arc::new(AtomicUsize::new(0));
    for rank in 0..2 {
        let (sender, receiver) = mpsc::channel();
        reply_sensitive(sender, Ok(Secret(Arc::clone(&erased))));
        let good = receive(receiver, rank);
        let error = Err(anyhow::anyhow!("peer failed"));
        let result = if rank == 0 {
            combine(good, error)
        } else {
            combine(error, good)
        };
        assert!(result.is_err());
        assert_eq!(erased.load(Ordering::SeqCst), rank + 1);
    }
    let (sender, receiver) = mpsc::channel();
    drop(receiver);
    reply_sensitive(sender, Ok(Secret(Arc::clone(&erased))));
    assert_eq!(erased.load(Ordering::SeqCst), 3);
    let (sender, receiver) = mpsc::channel();
    reply_sensitive(sender, Ok(Secret(Arc::clone(&erased))));
    drop(receiver);
    assert_eq!(erased.load(Ordering::SeqCst), 4);
}
