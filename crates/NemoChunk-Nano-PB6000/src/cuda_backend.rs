#[inline]
pub const fn align_batch_for_fp4_tensor_core(m: usize) -> usize {
    if m == 0 { 0 } else { m.div_ceil(16) * 16 }
}

pub const fn cuda_enabled() -> bool {
    cfg!(feature = "cuda")
}
