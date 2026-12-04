//! Horizontal (row-wise) weight fusion for `Q + K + V` and `gate_proj + up_proj`.

use half::bf16;

use crate::WeightsError;
use crate::nvfp4::{Nvfp4Tensor, f32_to_fp8_e4m3, fp8_e4m3_to_f32};

/// Borrowed 2D row-major matrix view `[rows, cols]`.
#[derive(Debug, Clone, Copy)]
pub struct MatrixView<'a, T> {
    pub data: &'a [T],
    pub rows: usize,
    pub cols: usize,
}

impl<'a, T> MatrixView<'a, T> {
    pub fn new(data: &'a [T], rows: usize, cols: usize) -> Self {
        Self { data, rows, cols }
    }
}

/// Owned row-major fused matrix `[sum(rows), cols]` with original row split boundaries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FusedMatrix<T> {
    pub data: Vec<T>,
    pub rows: usize,
    pub cols: usize,
    pub row_splits: Vec<usize>,
}

/// Concatenates 2D row-major matrices along the output row axis (`dim 0`).
///
/// Used to fuse projections sharing the same input activation (`Q + K + V` in full attention
/// layers, and `gate_proj + up_proj` in MoE routed and shared experts) into a single GEMM.
pub fn fuse_matrices_rowwise<T: Copy>(
    matrices: &[MatrixView<'_, T>],
) -> Result<FusedMatrix<T>, WeightsError> {
    if matrices.is_empty() {
        return Err(WeightsError::ShapeMismatch(
            "cannot fuse an empty list of matrices".to_string(),
        ));
    }

    let cols = matrices[0].cols;
    let mut total_rows = 0usize;
    let mut total_elems = 0usize;
    let mut row_splits = Vec::with_capacity(matrices.len());

    for (idx, m) in matrices.iter().enumerate() {
        if m.cols != cols {
            return Err(WeightsError::ShapeMismatch(format!(
                "matrix {idx} has {actual} columns, expected {cols}",
                actual = m.cols
            )));
        }
        let expected_len = m.rows.checked_mul(m.cols).ok_or_else(|| {
            WeightsError::ShapeMismatch(format!("matrix {idx} shape overflows element count"))
        })?;
        if m.data.len() != expected_len {
            return Err(WeightsError::ShapeMismatch(format!(
                "matrix {idx} buffer has {} elements, expected {} ({}x{})",
                m.data.len(),
                expected_len,
                m.rows,
                m.cols
            )));
        }
        total_rows = total_rows.checked_add(m.rows).ok_or_else(|| {
            WeightsError::ShapeMismatch("fused row count overflow".to_string())
        })?;
        total_elems = total_elems.checked_add(expected_len).ok_or_else(|| {
            WeightsError::ShapeMismatch("fused element count overflow".to_string())
        })?;
        row_splits.push(m.rows);
    }

    let mut data = Vec::with_capacity(total_elems);
    for m in matrices {
        data.extend_from_slice(m.data);
    }

    Ok(FusedMatrix {
        data,
        rows: total_rows,
        cols,
        row_splits,
    })
}

/// Horizontally fuses `q_proj`, `k_proj`, and `v_proj` BF16 weight matrices.
pub fn fuse_qkv_bf16(
    q: MatrixView<'_, bf16>,
    k: MatrixView<'_, bf16>,
    v: MatrixView<'_, bf16>,
) -> Result<FusedMatrix<bf16>, WeightsError> {
    fuse_matrices_rowwise(&[q, k, v])
}

/// Horizontally fuses MoE/MLP `gate_proj` and `up_proj` BF16 weight matrices.
pub fn fuse_gate_up_bf16(
    gate: MatrixView<'_, bf16>,
    up: MatrixView<'_, bf16>,
) -> Result<FusedMatrix<bf16>, WeightsError> {
    fuse_matrices_rowwise(&[gate, up])
}

/// Horizontally fuses NVFP4 block-16 quantized matrices along the output row axis.
///
/// When constituent tensors carry different per-tensor `weight_scale_2` values, the fused tensor
/// adopts `max(tensor_scale)` and rescales each constituent's FP8 E4M3 block scales by
/// `orig_scale / fused_scale`, matching SGLang and vLLM NVFP4 checkpoint fusion.
pub fn fuse_nvfp4_rowwise(tensors: &[&Nvfp4Tensor]) -> Result<Nvfp4Tensor, WeightsError> {
    if tensors.is_empty() {
        return Err(WeightsError::ShapeMismatch(
            "cannot fuse an empty list of NVFP4 tensors".to_string(),
        ));
    }

    let cols = tensors[0].cols;
    let mut total_rows = 0usize;
    let mut total_packed = 0usize;
    let mut total_scales = 0usize;
    let mut fused_tensor_scale = 0.0f32;

    for (idx, t) in tensors.iter().enumerate() {
        if t.cols != cols {
            return Err(WeightsError::ShapeMismatch(format!(
                "NVFP4 tensor {idx} has {} columns, expected {cols}",
                t.cols
            )));
        }
        total_rows = total_rows.checked_add(t.rows).ok_or_else(|| {
            WeightsError::ShapeMismatch("fused NVFP4 row count overflow".to_string())
        })?;
        total_packed = total_packed.checked_add(t.packed.len()).ok_or_else(|| {
            WeightsError::ShapeMismatch("fused NVFP4 packed byte overflow".to_string())
        })?;
        total_scales = total_scales.checked_add(t.block_scales.len()).ok_or_else(|| {
            WeightsError::ShapeMismatch("fused NVFP4 scale count overflow".to_string())
        })?;
        if t.tensor_scale > fused_tensor_scale {
            fused_tensor_scale = t.tensor_scale;
        }
    }

    if fused_tensor_scale == 0.0 {
        fused_tensor_scale = 1.0;
    }

    let mut packed = Vec::with_capacity(total_packed);
    let mut block_scales = Vec::with_capacity(total_scales);

    for t in tensors {
        packed.extend_from_slice(&t.packed);
        if (t.tensor_scale - fused_tensor_scale).abs() <= f32::EPSILON * fused_tensor_scale {
            block_scales.extend_from_slice(&t.block_scales);
        } else {
            let ratio = t.tensor_scale / fused_tensor_scale;
            for &scale_fp8 in &t.block_scales {
                let rescaled = fp8_e4m3_to_f32(scale_fp8) * ratio;
                block_scales.push(f32_to_fp8_e4m3(rescaled));
            }
        }
    }

    Nvfp4Tensor::from_raw(packed, block_scales, fused_tensor_scale, total_rows, cols)
}
