//! Minimal libibverbs FFI loaded with dlopen at runtime (no link-time dependency).

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::net::Ipv4Addr;
use std::ptr;
use std::sync::Arc;

use crate::TpError;

const RTLD_LAZY: c_int = 1;

pub const IBV_WR_RDMA_WRITE: u32 = 0;
pub const IBV_WR_RDMA_WRITE_WITH_IMM: u32 = 1;
// infiniband/verbs.h: IBV_SEND_FENCE=1, SIGNALED=2, SOLICITED=4, INLINE=8.
pub const IBV_SEND_SIGNALED: u32 = 2;
pub const IBV_SEND_INLINE: u32 = 8;
pub const RDMA_INFO_FLAG_WRITE_FLAG: u32 = 1;
pub const RDMA_INFO_FLAG_TAIL_FLAG: u32 = 2;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct IbvSge {
    pub addr: u64,
    pub length: u32,
    pub lkey: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct IbvQpCap {
    pub max_send_wr: u32,
    pub max_recv_wr: u32,
    pub max_send_sge: u32,
    pub max_recv_sge: u32,
    pub max_inline_data: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct IbvGlobalRoute {
    pub dgid: [u8; 16],
    pub flow_label: u32,
    pub sgid_index: u8,
    pub hop_limit: u8,
    pub traffic_class: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct IbvAhAttr {
    pub grh: IbvGlobalRoute,
    pub dlid: u16,
    pub sl: u8,
    pub src_path_bits: u8,
    pub static_rate: u8,
    pub is_global: u8,
    pub port_num: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct IbvQpAttr {
    pub qp_state: u32,
    pub cur_qp_state: u32,
    pub path_mtu: u32,
    pub path_mig_state: u32,
    pub qkey: u32,
    pub rq_psn: u32,
    pub sq_psn: u32,
    pub dest_qp_num: u32,
    pub qp_access_flags: u32,
    pub cap: IbvQpCap,
    pub ah_attr: IbvAhAttr,
    pub alt_ah_attr: IbvAhAttr,
    pub pkey_index: u16,
    pub alt_pkey_index: u16,
    pub en_sqd_async_notify: u8,
    pub sq_draining: u8,
    pub max_rd_atomic: u8,
    pub max_dest_rd_atomic: u8,
    pub min_rnr_timer: u8,
    pub port_num: u8,
    pub timeout: u8,
    pub retry_cnt: u8,
    pub rnr_retry: u8,
    pub alt_port_num: u8,
    pub alt_timeout: u8,
    pub rate_limit: u32,
    pub _tail: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct IbvQpInitAttr {
    pub qp_context: *mut c_void,
    pub send_cq: *mut c_void,
    pub recv_cq: *mut c_void,
    pub srq: *mut c_void,
    pub cap: IbvQpCap,
    pub qp_type: u32,
    pub sq_sig_all: i32,
}

#[repr(C)]
pub struct IbvSendWr {
    pub wr_id: u64,
    pub next: *mut IbvSendWr,
    pub sg_list: *mut IbvSge,
    pub num_sge: i32,
    pub opcode: u32,
    pub send_flags: u32,
    pub imm_data: u32,
    pub remote_addr: u64,
    pub rkey: u32,
    pub _pad0: u32,
    pub _rest: [u8; 72],
}

#[repr(C)]
pub struct IbvRecvWr {
    pub wr_id: u64,
    pub next: *mut IbvRecvWr,
    pub sg_list: *mut IbvSge,
    pub num_sge: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct IbvWc {
    pub wr_id: u64,
    pub status: u32,
    pub opcode: u32,
    pub vendor_err: u32,
    pub byte_len: u32,
    pub imm_data: u32,
    pub qp_num: u32,
    pub src_qp: u32,
    pub wc_flags: u32,
    pub pkey_index: u16,
    pub slid: u16,
    pub sl: u8,
    pub dlid_path_bits: u8,
}

impl Default for IbvWc {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
pub struct IbvPortAttrCompat {
    pub state: u32,
    pub max_mtu: u32,
    pub active_mtu: u32,
    pub gid_tbl_len: u32,
    pub rest: [u8; 240],
}

impl Default for IbvPortAttrCompat {
    fn default() -> Self {
        Self {
            state: 0,
            max_mtu: 0,
            active_mtu: 0,
            gid_tbl_len: 0,
            rest: [0; 240],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct IbvGidEntry {
    pub gid: [u8; 16],
    pub gid_index: u32,
    pub port_num: u32,
    pub gid_type: u32,
    pub ndev_ifindex: u32,
}

#[repr(C)]
pub struct IbvMrPrefix {
    pub context: *mut c_void,
    pub pd: *mut c_void,
    pub addr: *mut c_void,
    pub length: usize,
    pub handle: u32,
    pub lkey: u32,
    pub rkey: u32,
}

#[repr(C)]
struct IbvQpPrefix {
    _ptrs: [*mut c_void; 6],
    _handle: u32,
    qp_num: u32,
}

type FnGetDeviceList = unsafe extern "C" fn(*mut c_int) -> *mut *mut c_void;
type FnFreeDeviceList = unsafe extern "C" fn(*mut *mut c_void);
type FnGetDeviceName = unsafe extern "C" fn(*mut c_void) -> *const c_char;
type FnOpenDevice = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
type FnCloseDevice = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnQueryPort = unsafe extern "C" fn(*mut c_void, u8, *mut IbvPortAttrCompat) -> c_int;
type FnQueryGid = unsafe extern "C" fn(*mut c_void, u8, c_int, *mut [u8; 16]) -> c_int;
type FnQueryGidEx =
    unsafe extern "C" fn(*mut c_void, u32, u32, *mut IbvGidEntry, u32, usize) -> c_int;
type FnAllocPd = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
type FnDeallocPd = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnRegMr = unsafe extern "C" fn(*mut c_void, *mut c_void, usize, c_int) -> *mut c_void;
type FnDeregMr = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnCreateCq = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    *mut c_void,
    *mut c_void,
    c_int,
) -> *mut c_void;
type FnDestroyCq = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnCreateQp =
    unsafe extern "C" fn(*mut c_void, *mut IbvQpInitAttr) -> *mut c_void;
type FnDestroyQp = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnModifyQp = unsafe extern "C" fn(*mut c_void, *mut IbvQpAttr, c_int) -> c_int;
type FnPostSend =
    unsafe extern "C" fn(*mut c_void, *mut IbvSendWr, *mut *mut IbvSendWr) -> c_int;
type FnPostRecv =
    unsafe extern "C" fn(*mut c_void, *mut IbvRecvWr, *mut *mut IbvRecvWr) -> c_int;
type FnPollCq = unsafe extern "C" fn(*mut c_void, c_int, *mut IbvWc) -> c_int;

fn sym<T>(lib: *mut c_void, name: &str) -> Option<T> {
    let c = CString::new(name).ok()?;
    let p = unsafe { dlsym(lib, c.as_ptr()) };
    if p.is_null() {
        None
    } else {
        Some(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) })
    }
}

fn req_sym<T>(lib: *mut c_void, name: &str) -> Result<T, TpError> {
    sym(lib, name).ok_or_else(|| TpError::RdmaUnavailable(format!("missing symbol {}", name)))
}

pub struct VerbsApi {
    _lib: *mut c_void,
    get_device_list: FnGetDeviceList,
    free_device_list: FnFreeDeviceList,
    get_device_name: FnGetDeviceName,
    open_device: FnOpenDevice,
    close_device: FnCloseDevice,
    query_port: FnQueryPort,
    query_gid: FnQueryGid,
    query_gid_ex: Option<FnQueryGidEx>,
    alloc_pd: FnAllocPd,
    dealloc_pd: FnDeallocPd,
    reg_mr: FnRegMr,
    dereg_mr: FnDeregMr,
    create_cq: FnCreateCq,
    destroy_cq: FnDestroyCq,
    create_qp: FnCreateQp,
    destroy_qp: FnDestroyQp,
    modify_qp: FnModifyQp,
}

unsafe impl Send for VerbsApi {}
unsafe impl Sync for VerbsApi {}

impl VerbsApi {
    pub fn load() -> Result<Arc<Self>, TpError> {
        let name = CString::new("libibverbs.so.1").unwrap();
        let lib = unsafe { dlopen(name.as_ptr(), RTLD_LAZY) };
        if lib.is_null() {
            return Err(TpError::RdmaUnavailable(
                "failed to dlopen libibverbs.so.1".into(),
            ));
        }
        Ok(Arc::new(Self {
            _lib: lib,
            get_device_list: req_sym(lib, "ibv_get_device_list")?,
            free_device_list: req_sym(lib, "ibv_free_device_list")?,
            get_device_name: req_sym(lib, "ibv_get_device_name")?,
            open_device: req_sym(lib, "ibv_open_device")?,
            close_device: req_sym(lib, "ibv_close_device")?,
            query_port: req_sym(lib, "ibv_query_port")?,
            query_gid: req_sym(lib, "ibv_query_gid")?,
            query_gid_ex: sym(lib, "_ibv_query_gid_ex"),
            alloc_pd: req_sym(lib, "ibv_alloc_pd")?,
            dealloc_pd: req_sym(lib, "ibv_dealloc_pd")?,
            reg_mr: req_sym(lib, "ibv_reg_mr")?,
            dereg_mr: req_sym(lib, "ibv_dereg_mr")?,
            create_cq: req_sym(lib, "ibv_create_cq")?,
            destroy_cq: req_sym(lib, "ibv_destroy_cq")?,
            create_qp: req_sym(lib, "ibv_create_qp")?,
            destroy_qp: req_sym(lib, "ibv_destroy_qp")?,
            modify_qp: req_sym(lib, "ibv_modify_qp")?,
        }))
    }
}

pub fn gid_ipv4(gid: &[u8; 16]) -> Option<Ipv4Addr> {
    if gid[..10] == [0u8; 10] && gid[10] == 0xff && gid[11] == 0xff {
        Some(Ipv4Addr::new(gid[12], gid[13], gid[14], gid[15]))
    } else {
        None
    }
}

#[derive(Clone, Debug)]
pub struct SelectionInfo {
    pub device: String,
    pub gid: [u8; 16],
    pub gid_index: u32,
    pub mtu: u32,
}

pub struct Selection {
    pub api: Arc<VerbsApi>,
    pub ctx: *mut c_void,
    pub info: SelectionInfo,
}

unsafe impl Send for Selection {}

impl Drop for Selection {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe {
                (self.api.close_device)(self.ctx);
            }
        }
    }
}

impl VerbsApi {
    fn query_gid_type(&self, ctx: *mut c_void, port: u8, idx: u32) -> Option<u32> {
        if let Some(f) = self.query_gid_ex {
            let mut entry = IbvGidEntry {
                gid: [0; 16],
                gid_index: 0,
                port_num: 0,
                gid_type: 0,
                ndev_ifindex: 0,
            };
            let rc = unsafe { f(ctx, port as u32, idx, &mut entry, 0, 32) };
            if rc == 0 {
                return Some(entry.gid_type);
            }
        }
        None
    }

    pub fn select_rails(
        api: &Arc<Self>,
        bind_ip: Option<std::net::IpAddr>,
        ib_dev: Option<&str>,
        gid_index: Option<u32>,
        max_rails: usize,
    ) -> Result<Vec<Selection>, TpError> {
        let bind_v4 = match bind_ip {
            Some(std::net::IpAddr::V4(v4)) => Some(v4),
            Some(std::net::IpAddr::V6(_)) => None,
            None => None,
        };
        let mut n: c_int = 0;
        let list = unsafe { (api.get_device_list)(&mut n) };
        if list.is_null() || n <= 0 {
            return Err(TpError::RdmaUnavailable(
                "no RDMA devices reported by libibverbs".into(),
            ));
        }
        let dev_filter = ib_dev.filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"));
        let mut candidates: Vec<(i64, bool, *mut c_void, SelectionInfo)> = Vec::new();
        let mut seen_devs = Vec::new();
        for i in 0..n as usize {
            let dev = unsafe { *list.add(i) };
            if dev.is_null() {
                continue;
            }
            let name_ptr = unsafe { (api.get_device_name)(dev) };
            if name_ptr.is_null() {
                continue;
            }
            let name = unsafe { CStr::from_ptr(name_ptr) }
                .to_string_lossy()
                .into_owned();
            seen_devs.push(name.clone());
            if let Some(f) = dev_filter
                && f != name
            {
                continue;
            }
            let ctx = unsafe { (api.open_device)(dev) };
            if ctx.is_null() {
                continue;
            }
            let mut pa = IbvPortAttrCompat::default();
            let rc = unsafe { (api.query_port)(ctx, 1, &mut pa) };
            if rc != 0 || pa.state != 4 || pa.gid_tbl_len == 0 {
                unsafe {
                    (api.close_device)(ctx);
                }
                continue;
            }
            let mtu = pa.active_mtu.clamp(1, 5);
            let mut dev_best: Option<(i64, bool, SelectionInfo)> = None;
            for idx in 0..pa.gid_tbl_len.min(256) {
                let mut gid = [0u8; 16];
                let rc = unsafe { (api.query_gid)(ctx, 1, idx as c_int, &mut gid) };
                if rc != 0 || gid == [0u8; 16] {
                    continue;
                }
                if let Some(want) = gid_index
                    && want != idx
                {
                    continue;
                }
                let v4 = gid_ipv4(&gid);
                let gtype = api
                    .query_gid_type(ctx, 1, idx)
                    .unwrap_or(if idx % 2 == 1 { 2 } else { 1 });
                let matches_bind = match bind_v4 {
                    Some(b) => v4 == Some(b),
                    None => true,
                };
                if bind_v4.is_some() && !matches_bind && v4.is_none() {
                    continue;
                }
                let mut score: i64 = 0;
                if bind_v4.is_some() {
                    if matches_bind {
                        score += 10_000;
                    } else {
                        // Secondary rail (e.g. link-local twin device); still valid.
                        score += 50;
                    }
                }
                if gtype == 2 {
                    score += 100;
                }
                if v4.is_some() {
                    score += 20;
                }
                if gid_index.is_none() && idx == 3 {
                    score += 200;
                } else if gid_index == Some(idx) {
                    score += 300;
                }
                score += idx as i64;
                let info = SelectionInfo {
                    device: name.clone(),
                    gid,
                    gid_index: idx,
                    mtu,
                };
                match &dev_best {
                    Some((s, _, _)) if *s >= score => {}
                    _ => dev_best = Some((score, matches_bind, info)),
                }
            }
            match dev_best {
                Some((score, mb, info)) => candidates.push((score, mb, ctx, info)),
                None => unsafe {
                    (api.close_device)(ctx);
                },
            }
        }
        unsafe {
            (api.free_device_list)(list);
        }
        // Primary first (bind match / best score), deterministic tie break by device name.
        candidates.sort_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| a.3.device.cmp(&b.3.device))
        });
        if bind_v4.is_some() && !candidates.is_empty() && !candidates[0].1 {
            for (_, _, ctx, _) in candidates.drain(..) {
                unsafe {
                    (api.close_device)(ctx);
                }
            }
            return Err(TpError::RdmaUnavailable(format!(
                "no RDMA GID matches bind_ip {:?} (filter dev={:?}, gid_index={:?}; saw devices {:?})",
                bind_ip, dev_filter, gid_index, seen_devs
            )));
        }
        let take = max_rails.max(1).min(candidates.len());
        let mut out = Vec::with_capacity(take);
        for (idx, (_, _, ctx, info)) in candidates.into_iter().enumerate() {
            if idx < take {
                out.push(Selection {
                    api: Arc::clone(api),
                    ctx,
                    info,
                });
            } else {
                unsafe {
                    (api.close_device)(ctx);
                }
            }
        }
        if out.is_empty() {
            return Err(TpError::RdmaUnavailable(format!(
                "no usable RDMA device/GID (filter dev={:?}, bind_ip={:?}, gid_index={:?}; saw devices {:?})",
                dev_filter, bind_ip, gid_index, seen_devs
            )));
        }
        Ok(out)
    }
}

#[derive(Clone, Debug)]
pub struct RemoteRdmaInfo {
    pub qpn: u32,
    pub gid: [u8; 16],
    pub gid_index: u32,
    pub mtu: u32,
    pub rkey: u32,
    pub recv_ring_addr: u64,
    pub ack_addr: u64,
    pub slot_stride: u64,
    pub ctrl_addr: u64,
    pub flags: u32,
}

pub struct RdmaEndpoint {
    sel: Selection,
    pd: *mut c_void,
    cq: *mut c_void,
    qp: *mut c_void,
    mr: *mut c_void,
    lkey: u32,
    rkey: u32,
    qp_num: u32,
    recv_wr_sge: IbvSge,
    wf_scratch: Box<WriteFlagScratch>,
    post_send: FnPostSend,
    post_recv: FnPostRecv,
    poll_cq: FnPollCq,
    pub max_inline_data: u32,
    pub local_gid: [u8; 16],
    pub local_gid_index: u32,
    pub local_mtu: u32,
}

unsafe impl Send for RdmaEndpoint {}

fn errno_msg(op: &str) -> TpError {
    let e = std::io::Error::last_os_error();
    TpError::Rdma {
        op: op.to_string(),
        msg: e.to_string(),
    }
}

/// Parameters for a chained pure `RDMA_WRITE` + 8-byte inline flag write.
pub struct WriteFlagReq {
    pub local_addr: u64,
    pub len: u32,
    pub remote_addr: u64,
    pub remote_rkey: u32,
    pub flag_val: u64,
    pub remote_flag_addr: u64,
    pub signaled: bool,
    pub wr_id: u64,
}

/// Parameters for a single `RDMA_WRITE` (used by 1-WR embedded tail-flag mode).
pub struct WriteSingleReq {
    pub local_addr: u64,
    pub len: u32,
    pub remote_addr: u64,
    pub remote_rkey: u32,
    pub signaled: bool,
    pub wr_id: u64,
}

/// Heap-pinned persistent WR/SGE templates so the proxy loop never zeroes or
/// rebuilds `IbvSendWr` (`2 x 128 B`) per collective.
pub struct WriteFlagScratch {
    sge0: IbvSge,
    sge1: IbvSge,
    wr0: IbvSendWr,
    wr1: IbvSendWr,
    flag_val: u64,
}

unsafe impl Send for WriteFlagScratch {}

impl WriteFlagScratch {
    pub fn new(lkey: u32) -> Box<Self> {
        let zero_wr = || IbvSendWr {
            wr_id: 0,
            next: ptr::null_mut(),
            sg_list: ptr::null_mut(),
            num_sge: 1,
            opcode: IBV_WR_RDMA_WRITE,
            send_flags: 0,
            imm_data: 0,
            remote_addr: 0,
            rkey: 0,
            _pad0: 0,
            _rest: [0; 72],
        };
        let mut s = Box::new(Self {
            sge0: IbvSge {
                addr: 0,
                length: 0,
                lkey,
            },
            sge1: IbvSge {
                addr: 0,
                length: 8,
                lkey,
            },
            wr0: zero_wr(),
            wr1: zero_wr(),
            flag_val: 0,
        });
        let sge0_ptr = &raw mut s.sge0;
        let sge1_ptr = &raw mut s.sge1;
        let flag_ptr = (&raw mut s.flag_val) as u64;
        s.sge1.addr = flag_ptr;
        s.wr0.sg_list = sge0_ptr;
        s.wr1.sg_list = sge1_ptr;
        s
    }

    #[inline]
    pub fn prepare_chained(&mut self, req: &WriteFlagReq, max_inline_data: u32) -> *mut IbvSendWr {
        self.sge0.addr = req.local_addr;
        self.sge0.length = req.len;
        self.flag_val = req.flag_val.to_le();
        self.wr1.wr_id = if req.signaled { req.wr_id } else { 0 };
        self.wr1.next = ptr::null_mut();
        self.wr1.send_flags = IBV_SEND_INLINE | if req.signaled { IBV_SEND_SIGNALED } else { 0 };
        self.wr1.remote_addr = req.remote_flag_addr;
        self.wr1.rkey = req.remote_rkey;
        self.wr0.wr_id = 0;
        self.wr0.next = &raw mut self.wr1;
        self.wr0.send_flags = if req.len <= max_inline_data {
            IBV_SEND_INLINE
        } else {
            0
        };
        self.wr0.remote_addr = req.remote_addr;
        self.wr0.rkey = req.remote_rkey;
        &raw mut self.wr0
    }

    #[inline]
    pub fn prepare_single(&mut self, req: &WriteSingleReq, max_inline_data: u32) -> *mut IbvSendWr {
        self.sge0.addr = req.local_addr;
        self.sge0.length = req.len;
        self.wr0.wr_id = if req.signaled { req.wr_id } else { 0 };
        self.wr0.next = ptr::null_mut();
        let mut flags = if req.signaled { IBV_SEND_SIGNALED } else { 0 };
        if req.len <= max_inline_data {
            flags |= IBV_SEND_INLINE;
        }
        self.wr0.send_flags = flags;
        self.wr0.remote_addr = req.remote_addr;
        self.wr0.rkey = req.remote_rkey;
        &raw mut self.wr0
    }
}

impl RdmaEndpoint {
    pub fn new(
        sel: Selection,
        mr_addr: *mut c_void,
        mr_len: usize,
        rq_dummy_addr: *mut c_void,
        slot_stride: usize,
    ) -> Result<Self, TpError> {
        let api = Arc::clone(&sel.api);
        let pd = unsafe { (api.alloc_pd)(sel.ctx) };
        if pd.is_null() {
            return Err(errno_msg("ibv_alloc_pd"));
        }
        let mr = unsafe {
            (api.reg_mr)(
                pd,
                mr_addr,
                mr_len,
                1 | 2 | 4, // LOCAL_WRITE | REMOTE_WRITE | REMOTE_READ
            )
        };
        if mr.is_null() {
            unsafe {
                (api.dealloc_pd)(pd);
            }
            return Err(errno_msg("ibv_reg_mr"));
        }
        let (lkey, rkey) = unsafe {
            let mp = &*(mr as *const IbvMrPrefix);
            (mp.lkey, mp.rkey)
        };
        let cq = unsafe { (api.create_cq)(sel.ctx, 512, ptr::null_mut(), ptr::null_mut(), 0) };
        if cq.is_null() {
            unsafe {
                (api.dereg_mr)(mr);
                (api.dealloc_pd)(pd);
            }
            return Err(errno_msg("ibv_create_cq"));
        }
        let mut qp: *mut c_void = ptr::null_mut();
        let mut actual_inline: u32 = 0;
        for &want_inline in &[1024u32, 512, 256, 128, 64, 0] {
            let mut init_mut = IbvQpInitAttr {
                qp_context: ptr::null_mut(),
                send_cq: cq,
                recv_cq: cq,
                srq: ptr::null_mut(),
                cap: IbvQpCap {
                    max_send_wr: 256,
                    max_recv_wr: 128,
                    max_send_sge: 1,
                    max_recv_sge: 1,
                    max_inline_data: want_inline,
                },
                qp_type: 2, // IBV_QPT_RC
                sq_sig_all: 0,
            };
            qp = unsafe { (api.create_qp)(pd, &mut init_mut) };
            if !qp.is_null() {
                actual_inline = init_mut.cap.max_inline_data;
                break;
            }
        }
        if qp.is_null() {
            unsafe {
                (api.destroy_cq)(cq);
                (api.dereg_mr)(mr);
                (api.dealloc_pd)(pd);
            }
            return Err(errno_msg("ibv_create_qp"));
        }
        let qp_num = unsafe { (*(qp as *const IbvQpPrefix)).qp_num };
        let recv_wr_sge = IbvSge {
            addr: rq_dummy_addr as u64,
            length: slot_stride as u32,
            lkey,
        };
        // ibv_post_send / ibv_post_recv / ibv_poll_cq are static inline in
        // verbs.h and call through context->ops (embedded at offset 8).
        // Offsets verified against libibverbs 1.14.50 on aarch64/x86_64.
        let (post_send, post_recv, poll_cq) = unsafe {
            let ops = (sel.ctx as *const u8).add(8);
            let load = |off: usize| -> *const c_void {
                *(ops.add(off) as *const *const c_void)
            };
            let f_send: FnPostSend = std::mem::transmute(load(200));
            let f_recv: FnPostRecv = std::mem::transmute(load(208));
            let f_poll: FnPollCq = std::mem::transmute(load(88));
            (f_send, f_recv, f_poll)
        };
        Ok(Self {
            local_gid: sel.info.gid,
            local_gid_index: sel.info.gid_index,
            local_mtu: sel.info.mtu,
            sel,
            pd,
            cq,
            qp,
            mr,
            lkey,
            rkey,
            qp_num,
            recv_wr_sge,
            wf_scratch: WriteFlagScratch::new(lkey),
            post_send,
            post_recv,
            poll_cq,
            max_inline_data: actual_inline,
        })
    }

    pub fn local_info(
        &self,
        recv_ring_addr: u64,
        ack_addr: u64,
        slot_stride: u64,
        ctrl_addr: u64,
        flags: u32,
    ) -> RemoteRdmaInfo {
        RemoteRdmaInfo {
            qpn: self.qp_num,
            gid: self.local_gid,
            gid_index: self.local_gid_index,
            mtu: self.local_mtu,
            rkey: self.rkey,
            recv_ring_addr,
            ack_addr,
            slot_stride,
            ctrl_addr,
            flags,
        }
    }

    fn modify(&self, attr: &mut IbvQpAttr, mask: i32, stage: &str) -> Result<(), TpError> {
        let rc = unsafe { (self.sel.api.modify_qp)(self.qp, attr, mask) };
        if rc != 0 {
            return Err(TpError::Rdma {
                op: format!("ibv_modify_qp({})", stage),
                msg: std::io::Error::last_os_error().to_string(),
            });
        }
        Ok(())
    }

    pub fn connect(&self, remote: &RemoteRdmaInfo, prepost_recv: bool) -> Result<(), TpError> {
        let api = &self.sel.api;
        let zero_attr = || -> IbvQpAttr {
            unsafe { std::mem::zeroed() }
        };

        // RESET -> INIT
        let mut a = zero_attr();
        a.qp_state = 1; // INIT
        a.pkey_index = 0;
        a.port_num = 1;
        a.qp_access_flags = 1 | 2 | 4;
        let mask = (1 << 0) | (1 << 4) | (1 << 5) | (1 << 3);
        self.modify(&mut a, mask, "INIT")?;

        // INIT -> RTR
        let mut a = zero_attr();
        a.qp_state = 2; // RTR
        a.path_mtu = remote.mtu.clamp(1, 5);
        a.dest_qp_num = remote.qpn;
        a.rq_psn = 0;
        a.max_dest_rd_atomic = 1;
        a.min_rnr_timer = 12;
        a.ah_attr.grh.dgid = remote.gid;
        a.ah_attr.grh.flow_label = 0;
        a.ah_attr.grh.sgid_index = self.local_gid_index as u8;
        a.ah_attr.grh.hop_limit = 64;
        a.ah_attr.grh.traffic_class = 0;
        a.ah_attr.dlid = 0;
        a.ah_attr.sl = 0;
        a.ah_attr.src_path_bits = 0;
        a.ah_attr.static_rate = 0;
        a.ah_attr.is_global = 1;
        a.ah_attr.port_num = 1;
        let mask = (1 << 0) | (1 << 7) | (1 << 8) | (1 << 20) | (1 << 12) | (1 << 17) | (1 << 15);
        self.modify(&mut a, mask, "RTR")?;

        // RTR -> RTS
        let mut a = zero_attr();
        a.qp_state = 3; // RTS
        a.sq_psn = 0;
        a.timeout = 14;
        a.retry_cnt = 7;
        a.rnr_retry = 7;
        a.max_rd_atomic = 1;
        let mask = (1 << 0) | (1 << 9) | (1 << 10) | (1 << 11) | (1 << 16) | (1 << 13);
        self.modify(&mut a, mask, "RTS")?;

        // Pre-post receive WRs only when RDMA_WRITE_WITH_IMM notifications are active.
        if prepost_recv {
            for _ in 0..64 {
                self.post_recv_one()?;
            }
        }
        let _ = api;
        Ok(())
    }

    pub fn post_recv_one(&self) -> Result<(), TpError> {
        let mut sge = self.recv_wr_sge;
        let mut wr = IbvRecvWr {
            wr_id: 0,
            next: ptr::null_mut(),
            sg_list: &mut sge,
            num_sge: 1,
        };
        let mut bad: *mut IbvRecvWr = ptr::null_mut();
        let rc = unsafe { (self.post_recv)(self.qp, &mut wr, &mut bad) };
        if rc != 0 {
            return Err(errno_msg("ibv_post_recv"));
        }
        Ok(())
    }

    pub fn post_write_with_imm(
        &self,
        local_addr: u64,
        len: u32,
        remote_addr: u64,
        remote_rkey: u32,
        imm: u32,
        wr_id: u64,
    ) -> Result<(), TpError> {
        let mut sge = IbvSge {
            addr: local_addr,
            length: len,
            lkey: self.lkey,
        };
        let mut send_flags = IBV_SEND_SIGNALED;
        if len <= self.max_inline_data {
            send_flags |= IBV_SEND_INLINE;
        }
        let mut wr = IbvSendWr {
            wr_id,
            next: ptr::null_mut(),
            sg_list: &mut sge,
            num_sge: 1,
            opcode: IBV_WR_RDMA_WRITE_WITH_IMM,
            send_flags,
            imm_data: imm.to_be(),
            remote_addr,
            rkey: remote_rkey,
            _pad0: 0,
            _rest: [0; 72],
        };
        let mut bad: *mut IbvSendWr = ptr::null_mut();
        let rc = unsafe { (self.post_send)(self.qp, &mut wr, &mut bad) };
        if rc != 0 {
            return Err(errno_msg("ibv_post_send"));
        }
        Ok(())
    }

    /// Post a pure `IBV_WR_RDMA_WRITE` payload chained with an 8-byte inline
    /// `IBV_WR_RDMA_WRITE` flag straight into the peer's `SLOT_PEER_READY*`
    /// cache line in a single `ibv_post_send` doorbell using persistent WR templates.
    pub fn post_write_with_flag(&mut self, req: &WriteFlagReq) -> Result<(), TpError> {
        if self.max_inline_data < 8 {
            return Err(TpError::Rdma {
                op: "post_write_with_flag".into(),
                msg: format!(
                    "max_inline_data {} < 8 bytes required for inline flag write",
                    self.max_inline_data
                ),
            });
        }
        let wr0 = self.wf_scratch.prepare_chained(req, self.max_inline_data);
        let mut bad: *mut IbvSendWr = ptr::null_mut();
        let rc = unsafe { (self.post_send)(self.qp, wr0, &mut bad) };
        if rc != 0 {
            return Err(errno_msg("ibv_post_send"));
        }
        Ok(())
    }

    /// Post a single `IBV_WR_RDMA_WRITE` (payload + trailing generation word)
    /// in one WQE and one `ibv_post_send` doorbell using persistent WR templates.
    pub fn post_write_single(&mut self, req: &WriteSingleReq) -> Result<(), TpError> {
        let wr0 = self.wf_scratch.prepare_single(req, self.max_inline_data);
        let mut bad: *mut IbvSendWr = ptr::null_mut();
        let rc = unsafe { (self.post_send)(self.qp, wr0, &mut bad) };
        if rc != 0 {
            return Err(errno_msg("ibv_post_send"));
        }
        Ok(())
    }

    pub fn poll_cq(&self, out: &mut [IbvWc]) -> Result<usize, TpError> {
        let n = unsafe { (self.poll_cq)(self.cq, out.len() as c_int, out.as_mut_ptr()) };
        if n < 0 {
            Err(errno_msg("ibv_poll_cq"))
        } else {
            Ok(n as usize)
        }
    }
}

impl Drop for RdmaEndpoint {
    fn drop(&mut self) {
        let api = &self.sel.api;
        unsafe {
            if !self.qp.is_null() {
                (api.destroy_qp)(self.qp);
            }
            if !self.mr.is_null() {
                (api.dereg_mr)(self.mr);
            }
            if !self.cq.is_null() {
                (api.destroy_cq)(self.cq);
            }
            if !self.pd.is_null() {
                (api.dealloc_pd)(self.pd);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ffi_layout_matches_libibverbs_abi() {
        assert_eq!(std::mem::size_of::<IbvSendWr>(), 128);
        assert_eq!(std::mem::size_of::<IbvRecvWr>(), 32);
        assert_eq!(std::mem::size_of::<IbvWc>(), 48);
        assert_eq!(std::mem::size_of::<IbvQpAttr>(), 144);
        assert_eq!(std::mem::size_of::<IbvAhAttr>(), 32);
        assert_eq!(std::mem::size_of::<IbvQpInitAttr>(), 64);
        assert_eq!(std::mem::size_of::<IbvMrPrefix>(), 48);
    }

    #[test]
    fn parses_ipv4_mapped_gids() {
        let gid = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 10, 10, 2, 1];
        assert_eq!(gid_ipv4(&gid), Some(Ipv4Addr::new(10, 10, 2, 1)));
        let ll = [0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1];
        assert_eq!(gid_ipv4(&ll), None);
    }

    #[test]
    fn verbs_constants_match_linux_headers() {
        assert_eq!(IBV_WR_RDMA_WRITE, 0);
        assert_eq!(IBV_WR_RDMA_WRITE_WITH_IMM, 1);
        assert_eq!(IBV_SEND_SIGNALED, 2);
        assert_eq!(IBV_SEND_INLINE, 8);
        assert_eq!(RDMA_INFO_FLAG_WRITE_FLAG, 1);
        assert_eq!(RDMA_INFO_FLAG_TAIL_FLAG, 2);
    }

    #[test]
    fn write_flag_scratch_prepares_chained_and_single_wrs() {
        let mut s = WriteFlagScratch::new(0x1111_2222);
        let flag_ptr = (&raw mut s.flag_val) as u64;
        let wr0 = s.prepare_chained(
            &WriteFlagReq {
                local_addr: 0x1000,
                len: 6144,
                remote_addr: 0x2000,
                remote_rkey: 0xaaaa_bbbb,
                flag_val: 0x0102_0304_0506_0708,
                remote_flag_addr: 0x3000,
                signaled: true,
                wr_id: 32,
            },
            256,
        );
        unsafe {
            assert_eq!((*wr0).opcode, IBV_WR_RDMA_WRITE);
            assert_eq!((*wr0).send_flags, 0);
            assert_eq!((*wr0).remote_addr, 0x2000);
            assert_eq!((*wr0).rkey, 0xaaaa_bbbb);
            assert_eq!((*wr0).num_sge, 1);
            assert_eq!((*(*wr0).sg_list).addr, 0x1000);
            assert_eq!((*(*wr0).sg_list).length, 6144);
            assert_eq!((*(*wr0).sg_list).lkey, 0x1111_2222);
            assert_eq!((*wr0)._rest, [0; 72]);
            let wr1 = (*wr0).next;
            assert!(!wr1.is_null());
            assert_eq!((*wr1).next, ptr::null_mut());
            assert_eq!((*wr1).wr_id, 32);
            assert_eq!((*wr1).send_flags, IBV_SEND_INLINE | IBV_SEND_SIGNALED);
            assert_eq!((*wr1).remote_addr, 0x3000);
            assert_eq!((*(*wr1).sg_list).addr, flag_ptr);
            assert_eq!((*(*wr1).sg_list).length, 8);
            assert_eq!(s.flag_val, 0x0102_0304_0506_0708u64.to_le());
        }
        let wr_single = s.prepare_single(
            &WriteSingleReq {
                local_addr: 0x4000,
                len: 128,
                remote_addr: 0x5000,
                remote_rkey: 0xcccc_dddd,
                signaled: false,
                wr_id: 99,
            },
            256,
        );
        unsafe {
            assert_eq!((*wr_single).next, ptr::null_mut());
            assert_eq!((*wr_single).wr_id, 0);
            assert_eq!((*wr_single).send_flags, IBV_SEND_INLINE);
            assert_eq!((*wr_single).remote_addr, 0x5000);
            assert_eq!((*wr_single).rkey, 0xcccc_dddd);
            assert_eq!((*(*wr_single).sg_list).addr, 0x4000);
            assert_eq!((*(*wr_single).sg_list).length, 128);
        }
    }
}
