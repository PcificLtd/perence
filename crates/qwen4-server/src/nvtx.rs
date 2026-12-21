use std::ffi::CStr;

pub struct NvtxRange {
    active: bool,
}

impl Drop for NvtxRange {
    #[inline]
    fn drop(&mut self) {
        if self.active {
            pop();
        }
    }
}

#[inline]
pub fn range(name: &'static CStr) -> NvtxRange {
    let active = push(name);
    NvtxRange { active }
}

#[cfg(target_os = "linux")]
mod imp {
    use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
    use std::os::unix::ffi::OsStrExt;
    use std::ptr;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicPtr, Ordering};

    const NVTX_ETID_CALLBACKS: u32 = 1;
    const NVTX_ETID_VERSIONINFO: u32 = 3;
    const NVTX_CB_MODULE_CORE: u32 = 1;
    const NVTX_CB_MODULE_CORE2: u32 = 5;
    const NVTX_CBID_CORE_RANGE_PUSH_A: usize = 9;
    const NVTX_CBID_CORE_RANGE_POP: usize = 11;
    const NVTX_CBID_CORE2_INITIALIZE: usize = 15;
    const TABLE_SIZE: usize = 16;
    const TABLE_ARRAY_LEN: usize = TABLE_SIZE + 1;

    type RangePushAFn = unsafe extern "C" fn(*const c_char) -> c_int;
    type RangePopFn = unsafe extern "C" fn() -> c_int;
    type InitializeFn = unsafe extern "C" fn(*const c_void);
    type GetExportTableFn = unsafe extern "C" fn(u32) -> *const c_void;
    type InitInjectionFn = unsafe extern "C" fn(GetExportTableFn) -> c_int;

    #[repr(C)]
    struct ExportTableCallbacks {
        struct_size: usize,
        get_module_function_table: unsafe extern "C" fn(
            u32,
            *mut *mut *mut c_void,
            *mut c_uint,
        ) -> c_int,
    }

    #[repr(C)]
    struct ExportTableVersionInfo {
        struct_size: usize,
        version: u32,
        reserved0: u32,
        set_injection_nvtx_version: unsafe extern "C" fn(u32),
    }

    struct SyncSlotTable([*mut c_void; TABLE_ARRAY_LEN]);
    unsafe impl Send for SyncSlotTable {}
    unsafe impl Sync for SyncSlotTable {}

    const RTLD_LAZY: c_int = 1;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    static CORE_SLOTS: [AtomicPtr<c_void>; TABLE_SIZE] = [
        AtomicPtr::new(ptr::null_mut()),
        AtomicPtr::new(ptr::null_mut()),
        AtomicPtr::new(ptr::null_mut()),
        AtomicPtr::new(ptr::null_mut()),
        AtomicPtr::new(ptr::null_mut()),
        AtomicPtr::new(ptr::null_mut()),
        AtomicPtr::new(ptr::null_mut()),
        AtomicPtr::new(ptr::null_mut()),
        AtomicPtr::new(ptr::null_mut()),
        AtomicPtr::new(ptr::null_mut()),
        AtomicPtr::new(ptr::null_mut()),
        AtomicPtr::new(ptr::null_mut()),
        AtomicPtr::new(ptr::null_mut()),
        AtomicPtr::new(ptr::null_mut()),
        AtomicPtr::new(ptr::null_mut()),
        AtomicPtr::new(ptr::null_mut()),
    ];

    static CORE2_SLOTS: [AtomicPtr<c_void>; TABLE_SIZE] = [
        AtomicPtr::new(ptr::null_mut()),
        AtomicPtr::new(ptr::null_mut()),
        AtomicPtr::new(ptr::null_mut()),
        AtomicPtr::new(ptr::null_mut()),
        AtomicPtr::new(ptr::null_mut()),
        AtomicPtr::new(ptr::null_mut()),
        AtomicPtr::new(ptr::null_mut()),
        AtomicPtr::new(ptr::null_mut()),
        AtomicPtr::new(ptr::null_mut()),
        AtomicPtr::new(ptr::null_mut()),
        AtomicPtr::new(ptr::null_mut()),
        AtomicPtr::new(ptr::null_mut()),
        AtomicPtr::new(ptr::null_mut()),
        AtomicPtr::new(ptr::null_mut()),
        AtomicPtr::new(ptr::null_mut()),
        AtomicPtr::new(ptr::null_mut()),
    ];

    static CORE_PTRS: OnceLock<SyncSlotTable> = OnceLock::new();
    static CORE2_PTRS: OnceLock<SyncSlotTable> = OnceLock::new();

    fn build_slot_table(slots: &'static [AtomicPtr<c_void>; TABLE_SIZE]) -> SyncSlotTable {
        let mut ptrs = [ptr::null_mut(); TABLE_ARRAY_LEN];
        for idx in 1..TABLE_SIZE {
            ptrs[idx] = (&slots[idx] as *const AtomicPtr<c_void>)
                .cast_mut()
                .cast::<c_void>();
        }
        SyncSlotTable(ptrs)
    }

    unsafe extern "C" fn set_injection_nvtx_version(_version: u32) {}

    unsafe extern "C" fn get_module_function_table(
        module: u32,
        out_table: *mut *mut *mut c_void,
        out_size: *mut c_uint,
    ) -> c_int {
        let table = match module {
            NVTX_CB_MODULE_CORE => CORE_PTRS.get_or_init(|| build_slot_table(&CORE_SLOTS)),
            NVTX_CB_MODULE_CORE2 => CORE2_PTRS.get_or_init(|| build_slot_table(&CORE2_SLOTS)),
            _ => return 0,
        };
        if !out_table.is_null() {
            unsafe {
                *out_table = table.0.as_ptr().cast_mut();
            }
        }
        if !out_size.is_null() {
            unsafe {
                *out_size = TABLE_SIZE as c_uint;
            }
        }
        1
    }

    static EXPORT_CALLBACKS: ExportTableCallbacks = ExportTableCallbacks {
        struct_size: std::mem::size_of::<ExportTableCallbacks>(),
        get_module_function_table,
    };

    static EXPORT_VERSION: ExportTableVersionInfo = ExportTableVersionInfo {
        struct_size: std::mem::size_of::<ExportTableVersionInfo>(),
        version: 3,
        reserved0: 0,
        set_injection_nvtx_version,
    };

    unsafe extern "C" fn get_export_table(etid: u32) -> *const c_void {
        match etid {
            NVTX_ETID_CALLBACKS => (&raw const EXPORT_CALLBACKS).cast::<c_void>(),
            NVTX_ETID_VERSIONINFO => (&raw const EXPORT_VERSION).cast::<c_void>(),
            _ => ptr::null(),
        }
    }

    struct NvtxFns {
        push_a: Option<RangePushAFn>,
        pop: Option<RangePopFn>,
    }

    static NVTX_FNS: OnceLock<NvtxFns> = OnceLock::new();

    fn init_nvtx() -> NvtxFns {
        let Some(path) = std::env::var_os("NVTX_INJECTION64_PATH") else {
            return NvtxFns { push_a: None, pop: None };
        };
        if path.is_empty() {
            return NvtxFns { push_a: None, pop: None };
        }
        let Ok(c_path) = CString::new(path.as_bytes()) else {
            return NvtxFns { push_a: None, pop: None };
        };
        unsafe {
            let handle = dlopen(c_path.as_ptr(), RTLD_LAZY);
            if handle.is_null() {
                return NvtxFns { push_a: None, pop: None };
            }
            let sym = dlsym(handle, c"InitializeInjectionNvtx2".as_ptr());
            if sym.is_null() {
                return NvtxFns { push_a: None, pop: None };
            }
            let init_fn: InitInjectionFn = std::mem::transmute(sym);
            let ok = init_fn(get_export_table);
            if ok == 0 {
                return NvtxFns { push_a: None, pop: None };
            }
            let p_init = CORE2_SLOTS[NVTX_CBID_CORE2_INITIALIZE].load(Ordering::Acquire);
            if !p_init.is_null() {
                let nvtx_init: InitializeFn = std::mem::transmute(p_init);
                nvtx_init(ptr::null());
            }
            let p_push = CORE_SLOTS[NVTX_CBID_CORE_RANGE_PUSH_A].load(Ordering::Acquire);
            let p_pop = CORE_SLOTS[NVTX_CBID_CORE_RANGE_POP].load(Ordering::Acquire);
            NvtxFns {
                push_a: (!p_push.is_null()).then(|| std::mem::transmute::<*mut c_void, RangePushAFn>(p_push)),
                pop: (!p_pop.is_null()).then(|| std::mem::transmute::<*mut c_void, RangePopFn>(p_pop)),
            }
        }
    }

    #[inline]
    pub fn push(name: &'static CStr) -> bool {
        let fns = NVTX_FNS.get_or_init(init_nvtx);
        if let Some(f) = fns.push_a {
            unsafe {
                f(name.as_ptr());
            }
            true
        } else {
            false
        }
    }

    #[inline]
    pub fn pop() {
        if let Some(fns) = NVTX_FNS.get()
            && let Some(f) = fns.pop
        {
            unsafe {
                f();
            }
        }
    }
}

#[cfg(not(target_os = "linux"))]
mod imp {
    use std::ffi::CStr;

    #[inline]
    pub fn push(_name: &'static CStr) -> bool {
        false
    }

    #[inline]
    pub fn pop() {}
}

#[inline]
fn push(name: &'static CStr) -> bool {
    imp::push(name)
}

#[inline]
fn pop() {
    imp::pop();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvtx_range_is_safe_noop_without_profiler() {
        let r = range(c"unit_test_span");
        drop(r);
    }
}
