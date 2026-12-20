use crate::protocol::RequestId;
use crate::RdmaError;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex, RwLock};

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

pub const DEFAULT_MAX_RECORDED_TRANSFERS: usize = 4096;

pub const DEFAULT_ROCE_DEVICES: [&str; 2] = ["roceP2p1s0f1", "rocep1s0f1"];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct MemoryRegionId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct WorkRequestId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TransportKind {
    Loopback,
    IbverbsRoceV2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegisteredRegion {
    pub region_id: MemoryRegionId,
    pub base_addr: u64,
    pub length: usize,
    pub lkey: u32,
    pub rkey: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TransferTag {
    KvLayer {
        request_id: RequestId,
        model_layer_idx: usize,
        page_index: usize,
    },
    SsmState {
        request_id: RequestId,
    },
    ConvState {
        request_id: RequestId,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RdmaWriteOp {
    pub wr_id: WorkRequestId,
    pub local_region_id: MemoryRegionId,
    pub local_offset: u64,
    pub remote_addr: u64,
    pub rkey: u32,
    pub length: usize,
    pub tag: TransferTag,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WriteCompletion {
    pub wr_id: WorkRequestId,
    pub bytes_written: usize,
    pub tag: TransferTag,
}

pub trait RdmaTransport: Send + Sync {
    fn transport_kind(&self) -> TransportKind;

    fn post_rdma_write(&self, op: RdmaWriteOp) -> BoxFuture<'_, Result<WorkRequestId, RdmaError>>;

    fn poll_completion(
        &self,
        wr_id: WorkRequestId,
    ) -> BoxFuture<'_, Result<WriteCompletion, RdmaError>>;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordedTransfer {
    pub wr_id: WorkRequestId,
    pub local_region_id: MemoryRegionId,
    pub local_offset: u64,
    pub remote_addr: u64,
    pub rkey: u32,
    pub length: usize,
    pub tag: TransferTag,
}

#[derive(Debug)]
struct LoopbackRegion {
    meta: RegisteredRegion,
    buffer: Arc<RwLock<Vec<u8>>>,
}

#[derive(Debug, Default)]
struct LoopbackState {
    next_rkey: u32,
    next_base_addr: u64,
    regions_by_id: HashMap<MemoryRegionId, LoopbackRegion>,
    id_by_rkey: HashMap<u32, MemoryRegionId>,
    completions: HashMap<WorkRequestId, WriteCompletion>,
    recorded: VecDeque<RecordedTransfer>,
    max_recorded: Option<usize>,
}

#[derive(Debug)]
pub struct LoopbackTransport {
    state: Arc<Mutex<LoopbackState>>,
}

impl Default for LoopbackTransport {
    fn default() -> Self {
        Self::new()
    }
}

impl LoopbackTransport {
    pub fn new() -> Self {
        Self::with_recording_limit(Some(DEFAULT_MAX_RECORDED_TRANSFERS))
    }

    pub fn with_recording_limit(max_recorded: Option<usize>) -> Self {
        Self {
            state: Arc::new(Mutex::new(LoopbackState {
                next_rkey: 0x1000,
                next_base_addr: 0x0001_0000_0000,
                max_recorded,
                ..LoopbackState::default()
            })),
        }
    }

    pub fn register_buffer(
        &self,
        region_id: MemoryRegionId,
        buffer: Arc<RwLock<Vec<u8>>>,
    ) -> Result<RegisteredRegion, RdmaError> {
        let len = buffer
            .read()
            .map_err(|_| RdmaError::InvalidState("loopback buffer lock poisoned".into()))?
            .len();
        let mut guard = self
            .state
            .lock()
            .map_err(|_| RdmaError::InvalidState("loopback state lock poisoned".into()))?;
        let rkey = guard.next_rkey;
        guard.next_rkey = guard.next_rkey.wrapping_add(1);
        let base_addr = guard.next_base_addr;
        guard.next_base_addr = guard.next_base_addr.wrapping_add(0x0010_0000_0000);

        let meta = RegisteredRegion {
            region_id,
            base_addr,
            length: len,
            lkey: rkey,
            rkey,
        };
        guard.id_by_rkey.insert(rkey, region_id);
        guard
            .regions_by_id
            .insert(region_id, LoopbackRegion { meta, buffer });
        Ok(meta)
    }

    pub fn recorded_transfers(&self) -> Vec<RecordedTransfer> {
        self.state
            .lock()
            .map(|g| g.recorded.iter().cloned().collect())
            .unwrap_or_default()
    }

    pub fn clear_recorded_transfers(&self) {
        if let Ok(mut g) = self.state.lock() {
            g.recorded.clear();
        }
    }
}

impl RdmaTransport for LoopbackTransport {
    fn transport_kind(&self) -> TransportKind {
        TransportKind::Loopback
    }

    fn post_rdma_write(&self, op: RdmaWriteOp) -> BoxFuture<'_, Result<WorkRequestId, RdmaError>> {
        Box::pin(async move {
            let (src_buf, dst_buf, dst_meta) = {
                let guard = self
                    .state
                    .lock()
                    .map_err(|_| RdmaError::InvalidState("loopback state lock poisoned".into()))?;
                let src_region = guard
                    .regions_by_id
                    .get(&op.local_region_id)
                    .ok_or(RdmaError::UnknownRegion(op.local_region_id.0))?;
                let dst_id = guard
                    .id_by_rkey
                    .get(&op.rkey)
                    .copied()
                    .ok_or(RdmaError::InvalidRkey(op.rkey))?;
                let dst_region = guard
                    .regions_by_id
                    .get(&dst_id)
                    .ok_or(RdmaError::UnknownRegion(dst_id.0))?;
                (
                    Arc::clone(&src_region.buffer),
                    Arc::clone(&dst_region.buffer),
                    dst_region.meta,
                )
            };

            let dst_offset = op
                .remote_addr
                .checked_sub(dst_meta.base_addr)
                .ok_or(RdmaError::OutOfBounds {
                    offset: op.remote_addr,
                    len: op.length,
                    region_len: dst_meta.length,
                })?;

            let payload: Vec<u8> = {
                let src = src_buf
                    .read()
                    .map_err(|_| RdmaError::InvalidState("source buffer lock poisoned".into()))?;
                let start = op.local_offset as usize;
                let end = start.checked_add(op.length).ok_or(RdmaError::OutOfBounds {
                    offset: op.local_offset,
                    len: op.length,
                    region_len: src.len(),
                })?;
                if end > src.len() {
                    return Err(RdmaError::OutOfBounds {
                        offset: op.local_offset,
                        len: op.length,
                        region_len: src.len(),
                    });
                }
                src[start..end].to_vec()
            };

            {
                let mut dst = dst_buf
                    .write()
                    .map_err(|_| RdmaError::InvalidState("dest buffer lock poisoned".into()))?;
                let start = dst_offset as usize;
                let end = start.checked_add(op.length).ok_or(RdmaError::OutOfBounds {
                    offset: dst_offset,
                    len: op.length,
                    region_len: dst.len(),
                })?;
                if end > dst.len() {
                    return Err(RdmaError::OutOfBounds {
                        offset: dst_offset,
                        len: op.length,
                        region_len: dst.len(),
                    });
                }
                dst[start..end].copy_from_slice(&payload);
            }

            tokio::task::yield_now().await;

            let mut guard = self
                .state
                .lock()
                .map_err(|_| RdmaError::InvalidState("loopback state lock poisoned".into()))?;
            match guard.max_recorded {
                Some(0) => {}
                Some(limit) => {
                    while guard.recorded.len() >= limit {
                        guard.recorded.pop_front();
                    }
                    guard.recorded.push_back(RecordedTransfer {
                        wr_id: op.wr_id,
                        local_region_id: op.local_region_id,
                        local_offset: op.local_offset,
                        remote_addr: op.remote_addr,
                        rkey: op.rkey,
                        length: op.length,
                        tag: op.tag.clone(),
                    });
                }
                None => {
                    guard.recorded.push_back(RecordedTransfer {
                        wr_id: op.wr_id,
                        local_region_id: op.local_region_id,
                        local_offset: op.local_offset,
                        remote_addr: op.remote_addr,
                        rkey: op.rkey,
                        length: op.length,
                        tag: op.tag.clone(),
                    });
                }
            }
            guard.completions.insert(
                op.wr_id,
                WriteCompletion {
                    wr_id: op.wr_id,
                    bytes_written: op.length,
                    tag: op.tag,
                },
            );
            Ok(op.wr_id)
        })
    }

    fn poll_completion(
        &self,
        wr_id: WorkRequestId,
    ) -> BoxFuture<'_, Result<WriteCompletion, RdmaError>> {
        Box::pin(async move {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| RdmaError::InvalidState("loopback state lock poisoned".into()))?;
            guard
                .completions
                .remove(&wr_id)
                .ok_or(RdmaError::UnknownWorkRequest(wr_id.0))
        })
    }
}

#[cfg(feature = "rdma")]
pub mod ibverbs {
    use super::*;
    use libc::{c_char, c_int, c_uint, c_void};
    use std::ffi::{CStr, CString};
    use std::ptr;

    const IBV_ACCESS_LOCAL_WRITE: c_int = 1;
    const IBV_ACCESS_REMOTE_WRITE: c_int = 1 << 1;
    const IBV_ACCESS_REMOTE_READ: c_int = 1 << 2;

    const IBV_QPT_RC: c_uint = 2;

    const IBV_QPS_INIT: c_uint = 1;
    const IBV_QPS_RTR: c_uint = 2;
    const IBV_QPS_RTS: c_uint = 3;

    const IBV_MTU_4096: c_uint = 5;

    const IBV_QP_STATE: c_int = 1 << 0;
    const IBV_QP_ACCESS_FLAGS: c_int = 1 << 3;
    const IBV_QP_PKEY_INDEX: c_int = 1 << 4;
    const IBV_QP_PORT: c_int = 1 << 5;
    const IBV_QP_AV: c_int = 1 << 7;
    const IBV_QP_PATH_MTU: c_int = 1 << 8;
    const IBV_QP_TIMEOUT: c_int = 1 << 9;
    const IBV_QP_RETRY_CNT: c_int = 1 << 10;
    const IBV_QP_RNR_RETRY: c_int = 1 << 11;
    const IBV_QP_RQ_PSN: c_int = 1 << 12;
    const IBV_QP_MAX_QP_RD_ATOMIC: c_int = 1 << 13;
    const IBV_QP_MIN_RNR_TIMER: c_int = 1 << 15;
    const IBV_QP_SQ_PSN: c_int = 1 << 16;
    const IBV_QP_MAX_DEST_RD_ATOMIC: c_int = 1 << 17;
    const IBV_QP_DEST_QPN: c_int = 1 << 20;

    const IBV_WR_RDMA_WRITE: c_uint = 0;
    const IBV_SEND_SIGNALED: c_uint = 1 << 1;
    const IBV_WC_SUCCESS: c_uint = 0;

    #[repr(C)]
    struct IbvDevice {
        _opaque: [u8; 0],
    }

    #[repr(C)]
    struct IbvPd {
        _opaque: [u8; 0],
    }

    #[repr(C)]
    struct IbvCompChannel {
        _opaque: [u8; 0],
    }

    #[repr(C)]
    struct IbvSrq {
        _opaque: [u8; 0],
    }

    type PollCqFn = unsafe extern "C" fn(*mut IbvCq, c_int, *mut IbvWc) -> c_int;
    type PostSendFn =
        unsafe extern "C" fn(*mut IbvQp, *mut IbvSendWr, *mut *mut IbvSendWr) -> c_int;

    #[repr(C)]
    struct IbvContextOps {
        _compat_query_device: *const c_void,
        _compat_query_port: *const c_void,
        _compat_alloc_pd: *const c_void,
        _compat_dealloc_pd: *const c_void,
        _compat_reg_mr: *const c_void,
        _compat_rereg_mr: *const c_void,
        _compat_dereg_mr: *const c_void,
        alloc_mw: *const c_void,
        bind_mw: *const c_void,
        dealloc_mw: *const c_void,
        _compat_create_cq: *const c_void,
        poll_cq: Option<PollCqFn>,
        req_notify_cq: *const c_void,
        _compat_cq_event: *const c_void,
        _compat_resize_cq: *const c_void,
        _compat_destroy_cq: *const c_void,
        _compat_create_srq: *const c_void,
        _compat_modify_srq: *const c_void,
        _compat_query_srq: *const c_void,
        _compat_destroy_srq: *const c_void,
        post_srq_recv: *const c_void,
        _compat_create_qp: *const c_void,
        _compat_query_qp: *const c_void,
        _compat_modify_qp: *const c_void,
        _compat_destroy_qp: *const c_void,
        post_send: Option<PostSendFn>,
        post_recv: *const c_void,
        _compat_create_ah: *const c_void,
        _compat_destroy_ah: *const c_void,
        _compat_attach_mcast: *const c_void,
        _compat_detach_mcast: *const c_void,
        _compat_async_event: *const c_void,
    }

    #[repr(C)]
    struct IbvContext {
        device: *mut IbvDevice,
        ops: IbvContextOps,
        cmd_fd: c_int,
        async_fd: c_int,
        num_comp_vectors: c_int,
    }

    #[repr(C)]
    struct IbvCq {
        context: *mut IbvContext,
        channel: *mut IbvCompChannel,
        cq_context: *mut c_void,
        handle: u32,
        cqe: c_int,
    }

    #[repr(C)]
    struct IbvQp {
        context: *mut IbvContext,
        qp_context: *mut c_void,
        pd: *mut IbvPd,
        send_cq: *mut IbvCq,
        recv_cq: *mut IbvCq,
        srq: *mut IbvSrq,
        handle: u32,
        qp_num: u32,
        state: c_uint,
        qp_type: c_uint,
    }

    #[repr(C)]
    struct IbvMr {
        context: *mut IbvContext,
        pd: *mut IbvPd,
        addr: *mut c_void,
        length: usize,
        handle: u32,
        lkey: u32,
        rkey: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct IbvGid {
        raw: [u8; 16],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct IbvGlobalRoute {
        dgid: IbvGid,
        flow_label: u32,
        sgid_index: u8,
        hop_limit: u8,
        traffic_class: u8,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct IbvAhAttr {
        grh: IbvGlobalRoute,
        dlid: u16,
        sl: u8,
        src_path_bits: u8,
        static_rate: u8,
        is_global: u8,
        port_num: u8,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct IbvQpCap {
        max_send_wr: u32,
        max_recv_wr: u32,
        max_send_sge: u32,
        max_recv_sge: u32,
        max_inline_data: u32,
    }

    #[repr(C)]
    struct IbvQpInitAttr {
        qp_context: *mut c_void,
        send_cq: *mut IbvCq,
        recv_cq: *mut IbvCq,
        srq: *mut IbvSrq,
        cap: IbvQpCap,
        qp_type: c_uint,
        sq_sig_all: c_int,
    }

    #[repr(C)]
    struct IbvQpAttr {
        qp_state: c_uint,
        cur_qp_state: c_uint,
        path_mtu: c_uint,
        path_mig_state: c_uint,
        qkey: u32,
        rq_psn: u32,
        sq_psn: u32,
        dest_qp_num: u32,
        qp_access_flags: c_uint,
        cap: IbvQpCap,
        ah_attr: IbvAhAttr,
        alt_ah_attr: IbvAhAttr,
        pkey_index: u16,
        alt_pkey_index: u16,
        en_sqd_async_notify: u8,
        sq_draining: u8,
        max_rd_atomic: u8,
        max_dest_rd_atomic: u8,
        min_rnr_timer: u8,
        port_num: u8,
        timeout: u8,
        retry_cnt: u8,
        rnr_retry: u8,
        alt_port_num: u8,
        alt_timeout: u8,
        rate_limit: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct IbvSge {
        addr: u64,
        length: u32,
        lkey: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct IbvSendWrRdma {
        remote_addr: u64,
        rkey: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    union IbvSendWrUnion {
        rdma: IbvSendWrRdma,
        _padding: [u64; 4],
    }

    #[repr(C)]
    struct IbvSendWr {
        wr_id: u64,
        next: *mut IbvSendWr,
        sg_list: *mut IbvSge,
        num_sge: c_int,
        opcode: c_uint,
        send_flags: c_uint,
        imm_data: u32,
        wr: IbvSendWrUnion,
        qp_type_pad: [u64; 1],
        bind_mw_pad: [u64; 6],
    }

    #[cfg(test)]
    pub fn send_wr_abi_size() -> usize {
        std::mem::size_of::<IbvSendWr>()
    }

    #[cfg(test)]
    pub fn wc_abi_size() -> usize {
        std::mem::size_of::<IbvWc>()
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct IbvWc {
        wr_id: u64,
        status: c_uint,
        opcode: c_uint,
        vendor_err: u32,
        byte_len: u32,
        imm_data: u32,
        qp_num: u32,
        src_qp: u32,
        wc_flags: c_uint,
        pkey_index: u16,
        slid: u16,
        sl: u8,
        dlid_path_bits: u8,
    }

    type FnIbvGetDeviceList = unsafe extern "C" fn(*mut c_int) -> *mut *mut IbvDevice;
    type FnIbvFreeDeviceList = unsafe extern "C" fn(*mut *mut IbvDevice);
    type FnIbvGetDeviceName = unsafe extern "C" fn(*mut IbvDevice) -> *const c_char;
    type FnIbvOpenDevice = unsafe extern "C" fn(*mut IbvDevice) -> *mut IbvContext;
    type FnIbvCloseDevice = unsafe extern "C" fn(*mut IbvContext) -> c_int;
    type FnIbvAllocPd = unsafe extern "C" fn(*mut IbvContext) -> *mut IbvPd;
    type FnIbvDeallocPd = unsafe extern "C" fn(*mut IbvPd) -> c_int;
    type FnIbvRegMr =
        unsafe extern "C" fn(*mut IbvPd, *mut c_void, usize, c_int) -> *mut IbvMr;
    type FnIbvDeregMr = unsafe extern "C" fn(*mut IbvMr) -> c_int;
    type FnIbvCreateCq = unsafe extern "C" fn(
        *mut IbvContext,
        c_int,
        *mut c_void,
        *mut IbvCompChannel,
        c_int,
    ) -> *mut IbvCq;
    type FnIbvDestroyCq = unsafe extern "C" fn(*mut IbvCq) -> c_int;
    type FnIbvCreateQp = unsafe extern "C" fn(*mut IbvPd, *mut IbvQpInitAttr) -> *mut IbvQp;
    type FnIbvDestroyQp = unsafe extern "C" fn(*mut IbvQp) -> c_int;
    type FnIbvModifyQp = unsafe extern "C" fn(*mut IbvQp, *mut IbvQpAttr, c_int) -> c_int;
    type FnIbvQueryGid = unsafe extern "C" fn(*mut IbvContext, u8, c_int, *mut IbvGid) -> c_int;

    struct DlGuard(*mut c_void);

    impl DlGuard {
        fn into_raw(self) -> *mut c_void {
            let raw = self.0;
            std::mem::forget(self);
            raw
        }
    }

    impl Drop for DlGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    libc::dlclose(self.0);
                }
            }
        }
    }

    unsafe fn load_ibv_sym<T: Copy>(lib: *mut c_void, name: &str) -> Result<T, RdmaError> {
        let c_name = CString::new(name)
            .map_err(|_| RdmaError::Ibverbs(format!("invalid symbol name `{name}`")))?;
        let sym = unsafe { libc::dlsym(lib, c_name.as_ptr()) };
        if sym.is_null() {
            return Err(RdmaError::Ibverbs(format!(
                "missing symbol `{name}` in libibverbs"
            )));
        }
        Ok(unsafe { std::mem::transmute_copy(&sym) })
    }

    struct IbverbsApi {
        lib_handle: *mut c_void,
        get_device_list: FnIbvGetDeviceList,
        free_device_list: FnIbvFreeDeviceList,
        get_device_name: FnIbvGetDeviceName,
        open_device: FnIbvOpenDevice,
        close_device: FnIbvCloseDevice,
        alloc_pd: FnIbvAllocPd,
        dealloc_pd: FnIbvDeallocPd,
        reg_mr: FnIbvRegMr,
        dereg_mr: FnIbvDeregMr,
        create_cq: FnIbvCreateCq,
        destroy_cq: FnIbvDestroyCq,
        create_qp: FnIbvCreateQp,
        destroy_qp: FnIbvDestroyQp,
        modify_qp: FnIbvModifyQp,
        query_gid: FnIbvQueryGid,
    }

    impl IbverbsApi {
        fn load() -> Result<Self, RdmaError> {
            let candidates = ["libibverbs.so.1", "libibverbs.so"];
            let mut raw_handle = ptr::null_mut();
            for candidate in candidates {
                let Ok(c_path) = CString::new(candidate) else {
                    continue;
                };
                raw_handle =
                    unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
                if !raw_handle.is_null() {
                    break;
                }
            }
            if raw_handle.is_null() {
                return Err(RdmaError::Ibverbs(format!(
                    "none of {candidates:?} could be loaded on this host"
                )));
            }
            let guard = DlGuard(raw_handle);
            let lib = guard.0;
            let api = unsafe {
                Self {
                    lib_handle: lib,
                    get_device_list: load_ibv_sym(lib, "ibv_get_device_list")?,
                    free_device_list: load_ibv_sym(lib, "ibv_free_device_list")?,
                    get_device_name: load_ibv_sym(lib, "ibv_get_device_name")?,
                    open_device: load_ibv_sym(lib, "ibv_open_device")?,
                    close_device: load_ibv_sym(lib, "ibv_close_device")?,
                    alloc_pd: load_ibv_sym(lib, "ibv_alloc_pd")?,
                    dealloc_pd: load_ibv_sym(lib, "ibv_dealloc_pd")?,
                    reg_mr: load_ibv_sym(lib, "ibv_reg_mr")?,
                    dereg_mr: load_ibv_sym(lib, "ibv_dereg_mr")?,
                    create_cq: load_ibv_sym(lib, "ibv_create_cq")?,
                    destroy_cq: load_ibv_sym(lib, "ibv_destroy_cq")?,
                    create_qp: load_ibv_sym(lib, "ibv_create_qp")?,
                    destroy_qp: load_ibv_sym(lib, "ibv_destroy_qp")?,
                    modify_qp: load_ibv_sym(lib, "ibv_modify_qp")?,
                    query_gid: load_ibv_sym(lib, "ibv_query_gid")?,
                }
            };
            let _ = guard.into_raw();
            Ok(api)
        }
    }

    impl Drop for IbverbsApi {
        fn drop(&mut self) {
            if !self.lib_handle.is_null() {
                unsafe {
                    libc::dlclose(self.lib_handle);
                }
            }
        }
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct IbverbsConfig {
        pub preferred_devices: Vec<String>,
        pub ib_port: u8,
        pub gid_index: u8,
        pub cq_depth: i32,
        pub max_send_wr: u32,
        pub max_recv_wr: u32,
        pub max_send_sge: u32,
        pub max_recv_sge: u32,
    }

    impl Default for IbverbsConfig {
        fn default() -> Self {
            Self {
                preferred_devices: DEFAULT_ROCE_DEVICES
                    .iter()
                    .map(|s| (*s).to_string())
                    .collect(),
                ib_port: 1,
                gid_index: 3,
                cq_depth: 1024,
                max_send_wr: 512,
                max_recv_wr: 64,
                max_send_sge: 4,
                max_recv_sge: 4,
            }
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    pub struct RoceEndpointInfo {
        pub qp_num: u32,
        pub lid: u16,
        pub gid: [u8; 16],
        pub psn: u32,
    }

    struct RegisteredMrHandle {
        mr: *mut IbvMr,
        meta: RegisteredRegion,
    }

    struct IbverbsInner {
        api: IbverbsApi,
        config: IbverbsConfig,
        device_name: String,
        context: *mut IbvContext,
        pd: *mut IbvPd,
        cq: *mut IbvCq,
        qp: *mut IbvQp,
        local_endpoint: RoceEndpointInfo,
        regions: HashMap<MemoryRegionId, RegisteredMrHandle>,
        inflight_tags: HashMap<WorkRequestId, (usize, TransferTag)>,
        completed: HashMap<WorkRequestId, Result<WriteCompletion, String>>,
    }

    unsafe impl Send for IbverbsInner {}

    impl Drop for IbverbsInner {
        fn drop(&mut self) {
            unsafe {
                for (_, handle) in self.regions.drain() {
                    let _ = (self.api.dereg_mr)(handle.mr);
                }
                if !self.qp.is_null() {
                    let _ = (self.api.destroy_qp)(self.qp);
                }
                if !self.cq.is_null() {
                    let _ = (self.api.destroy_cq)(self.cq);
                }
                if !self.pd.is_null() {
                    let _ = (self.api.dealloc_pd)(self.pd);
                }
                if !self.context.is_null() {
                    let _ = (self.api.close_device)(self.context);
                }
            }
        }
    }

    pub struct IbverbsTransport {
        inner: Mutex<IbverbsInner>,
    }

    impl IbverbsTransport {
        pub fn open(config: IbverbsConfig) -> Result<Self, RdmaError> {
            let api = IbverbsApi::load()?;
            unsafe {
                let mut num_devices: c_int = 0;
                let dev_list = (api.get_device_list)(&mut num_devices);
                if dev_list.is_null() || num_devices <= 0 {
                    if !dev_list.is_null() {
                        (api.free_device_list)(dev_list);
                    }
                    return Err(RdmaError::Ibverbs("no InfiniBand/RoCE devices found".into()));
                }

                let mut chosen_dev: *mut IbvDevice = ptr::null_mut();
                let mut chosen_name = String::new();
                for preferred in &config.preferred_devices {
                    for i in 0..num_devices as isize {
                        let dev = *dev_list.offset(i);
                        if dev.is_null() {
                            continue;
                        }
                        let raw_name = (api.get_device_name)(dev);
                        if raw_name.is_null() {
                            continue;
                        }
                        let name = CStr::from_ptr(raw_name).to_string_lossy();
                        if name == preferred.as_str() {
                            chosen_dev = dev;
                            chosen_name = name.into_owned();
                            break;
                        }
                    }
                    if !chosen_dev.is_null() {
                        break;
                    }
                }
                if chosen_dev.is_null() {
                    let dev = *dev_list;
                    if !dev.is_null() {
                        chosen_dev = dev;
                        let raw_name = (api.get_device_name)(dev);
                        if !raw_name.is_null() {
                            chosen_name = CStr::from_ptr(raw_name).to_string_lossy().into_owned();
                        }
                    }
                }
                if chosen_dev.is_null() {
                    (api.free_device_list)(dev_list);
                    return Err(RdmaError::Ibverbs(
                        "failed to select an RDMA device handle".into(),
                    ));
                }

                let context = (api.open_device)(chosen_dev);
                (api.free_device_list)(dev_list);
                if context.is_null() {
                    return Err(RdmaError::Ibverbs(format!(
                        "ibv_open_device failed for {chosen_name}"
                    )));
                }

                let pd = (api.alloc_pd)(context);
                if pd.is_null() {
                    let _ = (api.close_device)(context);
                    return Err(RdmaError::Ibverbs("ibv_alloc_pd failed".into()));
                }

                let cq =
                    (api.create_cq)(context, config.cq_depth, ptr::null_mut(), ptr::null_mut(), 0);
                if cq.is_null() {
                    let _ = (api.dealloc_pd)(pd);
                    let _ = (api.close_device)(context);
                    return Err(RdmaError::Ibverbs("ibv_create_cq failed".into()));
                }

                let mut qp_init = IbvQpInitAttr {
                    qp_context: ptr::null_mut(),
                    send_cq: cq,
                    recv_cq: cq,
                    srq: ptr::null_mut(),
                    cap: IbvQpCap {
                        max_send_wr: config.max_send_wr,
                        max_recv_wr: config.max_recv_wr,
                        max_send_sge: config.max_send_sge,
                        max_recv_sge: config.max_recv_sge,
                        max_inline_data: 0,
                    },
                    qp_type: IBV_QPT_RC,
                    sq_sig_all: 0,
                };
                let qp = (api.create_qp)(pd, &mut qp_init);
                if qp.is_null() {
                    let _ = (api.destroy_cq)(cq);
                    let _ = (api.dealloc_pd)(pd);
                    let _ = (api.close_device)(context);
                    return Err(RdmaError::Ibverbs("ibv_create_qp failed".into()));
                }

                let mut gid = IbvGid { raw: [0u8; 16] };
                if (api.query_gid)(context, config.ib_port, c_int::from(config.gid_index), &mut gid)
                    != 0
                {
                    let _ = (api.destroy_qp)(qp);
                    let _ = (api.destroy_cq)(cq);
                    let _ = (api.dealloc_pd)(pd);
                    let _ = (api.close_device)(context);
                    return Err(RdmaError::Ibverbs("ibv_query_gid failed".into()));
                }

                let mut attr: IbvQpAttr = std::mem::zeroed();
                attr.qp_state = IBV_QPS_INIT;
                attr.pkey_index = 0;
                attr.port_num = config.ib_port;
                attr.qp_access_flags =
                    (IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ)
                        as c_uint;
                let init_mask =
                    IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS;
                if (api.modify_qp)(qp, &mut attr, init_mask) != 0 {
                    let _ = (api.destroy_qp)(qp);
                    let _ = (api.destroy_cq)(cq);
                    let _ = (api.dealloc_pd)(pd);
                    let _ = (api.close_device)(context);
                    return Err(RdmaError::Ibverbs(
                        "ibv_modify_qp(RESET -> INIT) failed".into(),
                    ));
                }

                let local_endpoint = RoceEndpointInfo {
                    qp_num: (*qp).qp_num,
                    lid: 0,
                    gid: gid.raw,
                    psn: 0,
                };

                Ok(Self {
                    inner: Mutex::new(IbverbsInner {
                        api,
                        config,
                        device_name: chosen_name,
                        context,
                        pd,
                        cq,
                        qp,
                        local_endpoint,
                        regions: HashMap::new(),
                        inflight_tags: HashMap::new(),
                        completed: HashMap::new(),
                    }),
                })
            }
        }

        pub fn device_name(&self) -> Result<String, RdmaError> {
            let guard = self
                .inner
                .lock()
                .map_err(|_| RdmaError::Ibverbs("ibverbs lock poisoned".into()))?;
            Ok(guard.device_name.clone())
        }

        pub fn local_endpoint(&self) -> Result<RoceEndpointInfo, RdmaError> {
            let guard = self
                .inner
                .lock()
                .map_err(|_| RdmaError::Ibverbs("ibverbs lock poisoned".into()))?;
            Ok(guard.local_endpoint)
        }

        pub fn connect_qp(&self, remote: RoceEndpointInfo) -> Result<(), RdmaError> {
            let guard = self
                .inner
                .lock()
                .map_err(|_| RdmaError::Ibverbs("ibverbs lock poisoned".into()))?;
            unsafe {
                let mut rtr: IbvQpAttr = std::mem::zeroed();
                rtr.qp_state = IBV_QPS_RTR;
                rtr.path_mtu = IBV_MTU_4096;
                rtr.dest_qp_num = remote.qp_num;
                rtr.rq_psn = remote.psn;
                rtr.max_dest_rd_atomic = 1;
                rtr.min_rnr_timer = 12;
                rtr.ah_attr.is_global = 1;
                rtr.ah_attr.port_num = guard.config.ib_port;
                rtr.ah_attr.grh.sgid_index = guard.config.gid_index;
                rtr.ah_attr.grh.hop_limit = 64;
                rtr.ah_attr.grh.dgid = IbvGid { raw: remote.gid };

                let rtr_mask = IBV_QP_STATE
                    | IBV_QP_AV
                    | IBV_QP_PATH_MTU
                    | IBV_QP_DEST_QPN
                    | IBV_QP_RQ_PSN
                    | IBV_QP_MAX_DEST_RD_ATOMIC
                    | IBV_QP_MIN_RNR_TIMER;
                if (guard.api.modify_qp)(guard.qp, &mut rtr, rtr_mask) != 0 {
                    return Err(RdmaError::Ibverbs(
                        "ibv_modify_qp(INIT -> RTR) failed".into(),
                    ));
                }

                let mut rts: IbvQpAttr = std::mem::zeroed();
                rts.qp_state = IBV_QPS_RTS;
                rts.timeout = 14;
                rts.retry_cnt = 7;
                rts.rnr_retry = 7;
                rts.sq_psn = guard.local_endpoint.psn;
                rts.max_rd_atomic = 1;

                let rts_mask = IBV_QP_STATE
                    | IBV_QP_TIMEOUT
                    | IBV_QP_RETRY_CNT
                    | IBV_QP_RNR_RETRY
                    | IBV_QP_SQ_PSN
                    | IBV_QP_MAX_QP_RD_ATOMIC;
                if (guard.api.modify_qp)(guard.qp, &mut rts, rts_mask) != 0 {
                    return Err(RdmaError::Ibverbs(
                        "ibv_modify_qp(RTR -> RTS) failed".into(),
                    ));
                }
            }
            Ok(())
        }

        /// # Safety
        /// `addr` must point to a valid writable allocation of at least `len` bytes that outlives the registered region.
        pub unsafe fn register_memory_region(
            &self,
            region_id: MemoryRegionId,
            addr: *mut c_void,
            len: usize,
        ) -> Result<RegisteredRegion, RdmaError> {
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| RdmaError::Ibverbs("ibverbs lock poisoned".into()))?;
            let access =
                IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
            let mr = unsafe { (guard.api.reg_mr)(guard.pd, addr, len, access) };
            if mr.is_null() {
                return Err(RdmaError::Ibverbs(format!(
                    "ibv_reg_mr failed for region {} (len={len})",
                    region_id.0
                )));
            }
            let meta = unsafe {
                RegisteredRegion {
                    region_id,
                    base_addr: addr as u64,
                    length: len,
                    lkey: (*mr).lkey,
                    rkey: (*mr).rkey,
                }
            };
            if let Some(prev) = guard
                .regions
                .insert(region_id, RegisteredMrHandle { mr, meta })
            {
                unsafe {
                    let _ = (guard.api.dereg_mr)(prev.mr);
                }
            }
            Ok(meta)
        }
    }

    impl RdmaTransport for IbverbsTransport {
        fn transport_kind(&self) -> TransportKind {
            TransportKind::IbverbsRoceV2
        }

        fn post_rdma_write(
            &self,
            op: RdmaWriteOp,
        ) -> BoxFuture<'_, Result<WorkRequestId, RdmaError>> {
            Box::pin(async move {
                let mut guard = self
                    .inner
                    .lock()
                    .map_err(|_| RdmaError::Ibverbs("ibverbs lock poisoned".into()))?;
                let region = guard
                    .regions
                    .get(&op.local_region_id)
                    .ok_or(RdmaError::UnknownRegion(op.local_region_id.0))?;
                let end = (op.local_offset as usize)
                    .checked_add(op.length)
                    .ok_or(RdmaError::OutOfBounds {
                        offset: op.local_offset,
                        len: op.length,
                        region_len: region.meta.length,
                    })?;
                if end > region.meta.length {
                    return Err(RdmaError::OutOfBounds {
                        offset: op.local_offset,
                        len: op.length,
                        region_len: region.meta.length,
                    });
                }
                let wr_len = u32::try_from(op.length).map_err(|_| {
                    RdmaError::Ibverbs("single RDMA write exceeds u32::MAX bytes".into())
                })?;

                let mut sge = IbvSge {
                    addr: region.meta.base_addr + op.local_offset,
                    length: wr_len,
                    lkey: region.meta.lkey,
                };
                let mut send_wr = IbvSendWr {
                    wr_id: op.wr_id.0,
                    next: ptr::null_mut(),
                    sg_list: &mut sge,
                    num_sge: 1,
                    opcode: IBV_WR_RDMA_WRITE,
                    send_flags: IBV_SEND_SIGNALED,
                    imm_data: 0,
                    wr: IbvSendWrUnion {
                        rdma: IbvSendWrRdma {
                            remote_addr: op.remote_addr,
                            rkey: op.rkey,
                        },
                    },
                    qp_type_pad: [0; 1],
                    bind_mw_pad: [0; 6],
                };
                let mut bad_wr: *mut IbvSendWr = ptr::null_mut();

                unsafe {
                    let post_fn = (*(*guard.qp).context)
                        .ops
                        .post_send
                        .ok_or_else(|| RdmaError::Ibverbs("provider missing post_send op".into()))?;
                    let rc = post_fn(guard.qp, &mut send_wr, &mut bad_wr);
                    if rc != 0 {
                        return Err(RdmaError::Ibverbs(format!("ibv_post_send failed: rc={rc}")));
                    }
                }

                guard.inflight_tags.insert(op.wr_id, (op.length, op.tag));
                Ok(op.wr_id)
            })
        }

        fn poll_completion(
            &self,
            wr_id: WorkRequestId,
        ) -> BoxFuture<'_, Result<WriteCompletion, RdmaError>> {
            Box::pin(async move {
                loop {
                    {
                        let mut guard = self
                            .inner
                            .lock()
                            .map_err(|_| RdmaError::Ibverbs("ibverbs lock poisoned".into()))?;
                        if let Some(outcome) = guard.completed.remove(&wr_id) {
                            return outcome.map_err(RdmaError::Ibverbs);
                        }
                        if !guard.inflight_tags.contains_key(&wr_id) {
                            return Err(RdmaError::UnknownWorkRequest(wr_id.0));
                        }

                        let mut raw_wcs: [IbvWc; 16] = unsafe { std::mem::zeroed() };
                        let polled = unsafe {
                            let poll_fn =
                                (*(*guard.cq).context).ops.poll_cq.ok_or_else(|| {
                                    RdmaError::Ibverbs("provider missing poll_cq op".into())
                                })?;
                            poll_fn(guard.cq, raw_wcs.len() as c_int, raw_wcs.as_mut_ptr())
                        };
                        if polled < 0 {
                            return Err(RdmaError::Ibverbs(format!(
                                "ibv_poll_cq failed: rc={polled}"
                            )));
                        }
                        for raw in raw_wcs.iter().take(polled as usize) {
                            let id = WorkRequestId(raw.wr_id);
                            let inflight = guard.inflight_tags.remove(&id);
                            if raw.status != IBV_WC_SUCCESS {
                                guard.completed.insert(
                                    id,
                                    Err(format!(
                                        "work completion error for wr_id={}: status={}, vendor_err={}",
                                        raw.wr_id, raw.status, raw.vendor_err
                                    )),
                                );
                            } else if let Some((expected_len, tag)) = inflight {
                                let wc = WriteCompletion {
                                    wr_id: id,
                                    bytes_written: expected_len,
                                    tag,
                                };
                                guard.completed.insert(id, Ok(wc));
                            }
                        }
                        if let Some(outcome) = guard.completed.remove(&wr_id) {
                            return outcome.map_err(RdmaError::Ibverbs);
                        }
                    }
                    tokio::task::yield_now().await;
                }
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn loopback_transport_copies_exact_bytes_and_validates_bounds() {
        let transport = LoopbackTransport::new();
        let src_buf = Arc::new(RwLock::new((0..256u16).map(|x| (x & 0xFF) as u8).collect()));
        let dst_buf = Arc::new(RwLock::new(vec![0u8; 256]));

        let src_reg = transport
            .register_buffer(MemoryRegionId(1), Arc::clone(&src_buf))
            .unwrap();
        let dst_reg = transport
            .register_buffer(MemoryRegionId(2), Arc::clone(&dst_buf))
            .unwrap();
        assert_ne!(src_reg.rkey, dst_reg.rkey);

        let wr = transport
            .post_rdma_write(RdmaWriteOp {
                wr_id: WorkRequestId(1),
                local_region_id: MemoryRegionId(1),
                local_offset: 32,
                remote_addr: dst_reg.base_addr + 64,
                rkey: dst_reg.rkey,
                length: 96,
                tag: TransferTag::SsmState {
                    request_id: RequestId::new("req-copy"),
                },
            })
            .await
            .unwrap();
        let wc = transport.poll_completion(wr).await.unwrap();
        assert_eq!(wc.bytes_written, 96);

        {
            let dst_guard = dst_buf.read().unwrap();
            assert_eq!(&dst_guard[64..160], &src_buf.read().unwrap()[32..128]);
            assert!(dst_guard[..64].iter().all(|&b| b == 0));
        }

        let bad = transport
            .post_rdma_write(RdmaWriteOp {
                wr_id: WorkRequestId(2),
                local_region_id: MemoryRegionId(1),
                local_offset: 0,
                remote_addr: dst_reg.base_addr,
                rkey: 0xDEAD_BEEF,
                length: 16,
                tag: TransferTag::SsmState {
                    request_id: RequestId::new("req-bad"),
                },
            })
            .await;
        assert!(matches!(bad, Err(RdmaError::InvalidRkey(0xDEAD_BEEF))));
    }

    #[tokio::test]
    async fn loopback_transport_bounds_recorded_transfer_history() {
        let transport = LoopbackTransport::new();
        let src = Arc::new(RwLock::new(vec![1u8; 16]));
        let dst = Arc::new(RwLock::new(vec![0u8; 16]));
        transport.register_buffer(MemoryRegionId(1), src).unwrap();
        let dst_reg = transport.register_buffer(MemoryRegionId(2), dst).unwrap();

        let total = DEFAULT_MAX_RECORDED_TRANSFERS + 25;
        for i in 0..total {
            let wr = transport
                .post_rdma_write(RdmaWriteOp {
                    wr_id: WorkRequestId(i as u64 + 1),
                    local_region_id: MemoryRegionId(1),
                    local_offset: 0,
                    remote_addr: dst_reg.base_addr,
                    rkey: dst_reg.rkey,
                    length: 4,
                    tag: TransferTag::SsmState {
                        request_id: RequestId::new(format!("r-{i}")),
                    },
                })
                .await
                .unwrap();
            let _ = transport.poll_completion(wr).await.unwrap();
        }
        let recorded = transport.recorded_transfers();
        assert_eq!(recorded.len(), DEFAULT_MAX_RECORDED_TRANSFERS);
        assert_eq!(recorded.first().unwrap().wr_id, WorkRequestId(26));
        assert_eq!(recorded.last().unwrap().wr_id, WorkRequestId(total as u64));

        let disabled = LoopbackTransport::with_recording_limit(Some(0));
        let src2 = Arc::new(RwLock::new(vec![2u8; 8]));
        let dst2 = Arc::new(RwLock::new(vec![0u8; 8]));
        disabled.register_buffer(MemoryRegionId(1), src2).unwrap();
        let dst2_reg = disabled.register_buffer(MemoryRegionId(2), dst2).unwrap();
        let wr = disabled
            .post_rdma_write(RdmaWriteOp {
                wr_id: WorkRequestId(1),
                local_region_id: MemoryRegionId(1),
                local_offset: 0,
                remote_addr: dst2_reg.base_addr,
                rkey: dst2_reg.rkey,
                length: 4,
                tag: TransferTag::SsmState {
                    request_id: RequestId::new("off"),
                },
            })
            .await
            .unwrap();
        let _ = disabled.poll_completion(wr).await.unwrap();
        assert!(disabled.recorded_transfers().is_empty());
    }

    #[cfg(feature = "rdma")]
    #[test]
    fn ibverbs_abi_sizes_and_dynamic_load_fallback_without_libibverbs() {
        assert_eq!(ibverbs::send_wr_abi_size(), 128);
        assert_eq!(ibverbs::wc_abi_size(), 48);

        let res = ibverbs::IbverbsTransport::open(ibverbs::IbverbsConfig::default());
        if let Err(err) = res {
            assert!(
                matches!(err, RdmaError::Ibverbs(_)),
                "unexpected ibverbs error: {err:?}"
            );
        }
    }
}
