//! Workload-aware MoE expert reordering to pack hot coding experts contiguously at physical `0..K`.

use qwen4_core::{NUM_EXPERTS, NUM_LAYERS};

use crate::WeightsError;
use crate::hugepages::AlignedHugeBuffer;
use crate::nvfp4::Nvfp4Tensor;

/// Per-layer activation frequency tracker across MoE experts (`NUM_EXPERTS = 256` default).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertFrequencyTracker {
    num_layers: usize,
    num_experts: usize,
    counts: Vec<Vec<u64>>,
}

impl ExpertFrequencyTracker {
    /// Creates a tracker sized for `Qwen4-35B-A3B` (`NUM_LAYERS = 40`, `NUM_EXPERTS = 256`).
    pub fn for_qwen4() -> Self {
        Self::new(NUM_LAYERS, NUM_EXPERTS).expect("NUM_LAYERS and NUM_EXPERTS are non-zero")
    }

    /// Creates a tracker for `num_layers` layers and `num_experts` experts per layer.
    pub fn new(num_layers: usize, num_experts: usize) -> Result<Self, WeightsError> {
        if num_layers == 0 || num_experts == 0 {
            return Err(WeightsError::InvalidExpertLayout(format!(
                "num_layers ({num_layers}) and num_experts ({num_experts}) must be > 0"
            )));
        }
        Ok(Self {
            num_layers,
            num_experts,
            counts: vec![vec![0u64; num_experts]; num_layers],
        })
    }

    /// Creates a single-layer tracker for `num_experts` experts.
    pub fn single_layer(num_experts: usize) -> Result<Self, WeightsError> {
        Self::new(1, num_experts)
    }

    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    pub fn num_experts(&self) -> usize {
        self.num_experts
    }

    /// Records a single activation of `expert_id` in `layer`.
    pub fn record(&mut self, layer: usize, expert_id: usize) -> Result<(), WeightsError> {
        self.record_with_count(layer, expert_id, 1)
    }

    /// Records `count` activations of `expert_id` in `layer`.
    pub fn record_with_count(
        &mut self,
        layer: usize,
        expert_id: usize,
        count: u64,
    ) -> Result<(), WeightsError> {
        let layer_counts = self.counts.get_mut(layer).ok_or_else(|| {
            WeightsError::InvalidExpertLayout(format!(
                "layer {layer} out of bounds (num_layers = {})",
                self.num_layers
            ))
        })?;
        let slot = layer_counts.get_mut(expert_id).ok_or_else(|| {
            WeightsError::InvalidExpertLayout(format!(
                "expert_id {expert_id} out of bounds (num_experts = {})",
                self.num_experts
            ))
        })?;
        *slot = slot.saturating_add(count);
        Ok(())
    }

    /// Records a batch of routed expert IDs for `layer`.
    pub fn record_batch(&mut self, layer: usize, expert_ids: &[usize]) -> Result<(), WeightsError> {
        for &expert_id in expert_ids {
            self.record(layer, expert_id)?;
        }
        Ok(())
    }

    /// Returns the per-expert activation counts for `layer`.
    pub fn counts(&self, layer: usize) -> Result<&[u64], WeightsError> {
        self.counts
            .get(layer)
            .map(Vec::as_slice)
            .ok_or_else(|| {
                WeightsError::InvalidExpertLayout(format!(
                    "layer {layer} out of bounds (num_layers = {})",
                    self.num_layers
                ))
            })
    }

    /// Returns total recorded activations for `layer`.
    pub fn total_activations(&self, layer: usize) -> Result<u64, WeightsError> {
        Ok(self
            .counts(layer)?
            .iter()
            .fold(0u64, |acc, &c| acc.saturating_add(c)))
    }

    /// Computes a hot-first `ExpertPermutation` placing the `top_k` hottest experts at `0..top_k`.
    pub fn compute_permutation(
        &self,
        layer: usize,
        top_k: usize,
    ) -> Result<ExpertPermutation, WeightsError> {
        let layer_counts = self.counts(layer)?;
        ExpertPermutation::from_frequencies(layer_counts, top_k)
    }

    /// Resets all activation counters across all layers to zero.
    pub fn reset(&mut self) {
        for layer_counts in &mut self.counts {
            layer_counts.fill(0);
        }
    }
}

/// Bijective permutation mapping logical router expert IDs to hot-first physical slots.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertPermutation {
    pub logical_to_physical: Vec<usize>,
    pub physical_to_logical: Vec<usize>,
    pub hot_count: usize,
}

impl ExpertPermutation {
    /// Computes the optimal hot-first permutation from activation `counts`, placing the `top_k`
    /// hottest experts contiguously at physical indices `0..top_k` (descending count, ascending
    /// logical ID on ties).
    pub fn from_frequencies(counts: &[u64], top_k: usize) -> Result<Self, WeightsError> {
        if counts.is_empty() {
            return Err(WeightsError::InvalidExpertLayout(
                "cannot build ExpertPermutation from empty frequency slice".to_string(),
            ));
        }

        let mut physical_to_logical: Vec<usize> = (0..counts.len()).collect();
        physical_to_logical.sort_by(|&a, &b| counts[b].cmp(&counts[a]).then_with(|| a.cmp(&b)));

        let mut logical_to_physical = vec![0usize; counts.len()];
        for (phys, &logical) in physical_to_logical.iter().enumerate() {
            logical_to_physical[logical] = phys;
        }

        Ok(Self {
            logical_to_physical,
            physical_to_logical,
            hot_count: top_k.min(counts.len()),
        })
    }

    /// Returns an identity permutation of size `num_experts`.
    pub fn identity(num_experts: usize) -> Result<Self, WeightsError> {
        if num_experts == 0 {
            return Err(WeightsError::InvalidExpertLayout(
                "num_experts must be > 0 for identity permutation".to_string(),
            ));
        }
        let ids: Vec<usize> = (0..num_experts).collect();
        Ok(Self {
            logical_to_physical: ids.clone(),
            physical_to_logical: ids,
            hot_count: 0,
        })
    }

    pub fn num_experts(&self) -> usize {
        self.logical_to_physical.len()
    }

    pub fn hot_count(&self) -> usize {
        self.hot_count
    }

    /// O(1) lookup from logical expert ID to physical slot index.
    pub fn physical_index(&self, logical_expert: usize) -> Result<usize, WeightsError> {
        self.logical_to_physical
            .get(logical_expert)
            .copied()
            .ok_or_else(|| {
                WeightsError::InvalidExpertLayout(format!(
                    "logical expert {logical_expert} out of bounds (num_experts = {})",
                    self.num_experts()
                ))
            })
    }

    /// O(1) lookup from physical slot index to original logical expert ID.
    pub fn logical_index(&self, physical_slot: usize) -> Result<usize, WeightsError> {
        self.physical_to_logical
            .get(physical_slot)
            .copied()
            .ok_or_else(|| {
                WeightsError::InvalidExpertLayout(format!(
                    "physical slot {physical_slot} out of bounds (num_experts = {})",
                    self.num_experts()
                ))
            })
    }

    /// Returns `true` if `logical_expert` resides in the contiguous hot prefix `0..hot_count`.
    pub fn is_hot(&self, logical_expert: usize) -> bool {
        self.logical_to_physical
            .get(logical_expert)
            .is_some_and(|&phys| phys < self.hot_count)
    }

    /// Returns the logical expert IDs occupying the contiguous hot prefix `0..hot_count`.
    pub fn hot_logical_experts(&self) -> &[usize] {
        &self.physical_to_logical[..self.hot_count]
    }
}

/// Physically reordered NVFP4 MoE expert bank backed by a contiguous 2 MiB huge-page buffer.
#[derive(Debug, Clone, PartialEq)]
pub struct ReorderedNvfp4Experts {
    packed_weights: AlignedHugeBuffer,
    block_scales: Vec<u8>,
    tensor_scales: Vec<f32>,
    rows_per_expert: usize,
    cols_per_expert: usize,
    packed_bytes_per_expert: usize,
    scales_per_expert: usize,
    permutation: ExpertPermutation,
}

impl ReorderedNvfp4Experts {
    pub fn num_experts(&self) -> usize {
        self.permutation.num_experts()
    }

    pub fn rows_per_expert(&self) -> usize {
        self.rows_per_expert
    }

    pub fn cols_per_expert(&self) -> usize {
        self.cols_per_expert
    }

    pub fn packed_bytes_per_expert(&self) -> usize {
        self.packed_bytes_per_expert
    }

    pub fn scales_per_expert(&self) -> usize {
        self.scales_per_expert
    }

    /// Contiguous byte span of the `0..hot_count` hot expert prefix inside `packed_buffer()`.
    pub fn hot_prefix_packed_bytes(&self) -> usize {
        self.permutation.hot_count * self.packed_bytes_per_expert
    }

    pub fn permutation(&self) -> &ExpertPermutation {
        &self.permutation
    }

    pub fn packed_buffer(&self) -> &AlignedHugeBuffer {
        &self.packed_weights
    }

    pub fn physical_packed_slice(&self, physical_idx: usize) -> Result<&[u8], WeightsError> {
        if physical_idx >= self.num_experts() {
            return Err(WeightsError::InvalidExpertLayout(format!(
                "physical expert index {physical_idx} out of bounds (num_experts = {})",
                self.num_experts()
            )));
        }
        let start = physical_idx * self.packed_bytes_per_expert;
        Ok(&self.packed_weights[start..start + self.packed_bytes_per_expert])
    }

    pub fn physical_scales_slice(&self, physical_idx: usize) -> Result<&[u8], WeightsError> {
        if physical_idx >= self.num_experts() {
            return Err(WeightsError::InvalidExpertLayout(format!(
                "physical expert index {physical_idx} out of bounds (num_experts = {})",
                self.num_experts()
            )));
        }
        let start = physical_idx * self.scales_per_expert;
        Ok(&self.block_scales[start..start + self.scales_per_expert])
    }

    pub fn physical_tensor_scale(&self, physical_idx: usize) -> Result<f32, WeightsError> {
        self.tensor_scales
            .get(physical_idx)
            .copied()
            .ok_or_else(|| {
                WeightsError::InvalidExpertLayout(format!(
                    "physical expert index {physical_idx} out of bounds (num_experts = {})",
                    self.num_experts()
                ))
            })
    }

    /// Reconstructs the `Nvfp4Tensor` stored at physical slot `physical_idx`.
    pub fn physical_expert(&self, physical_idx: usize) -> Result<Nvfp4Tensor, WeightsError> {
        let packed = self.physical_packed_slice(physical_idx)?.to_vec();
        let scales = self.physical_scales_slice(physical_idx)?.to_vec();
        let tensor_scale = self.physical_tensor_scale(physical_idx)?;
        Nvfp4Tensor::from_raw(
            packed,
            scales,
            tensor_scale,
            self.rows_per_expert,
            self.cols_per_expert,
        )
    }

    /// Looks up logical expert `logical_idx` via `logical_to_physical` and returns its `Nvfp4Tensor`.
    pub fn logical_expert(&self, logical_idx: usize) -> Result<Nvfp4Tensor, WeightsError> {
        let physical_idx = self.permutation.physical_index(logical_idx)?;
        self.physical_expert(physical_idx)
    }

    /// Dequantizes logical expert `logical_idx` through `logical_to_physical` into `f32`.
    pub fn dequantize_logical_f32(&self, logical_idx: usize) -> Result<Vec<f32>, WeightsError> {
        Ok(self.logical_expert(logical_idx)?.unpack_f32())
    }
}

/// Physically repacks NVFP4 expert weight tensors into hot-first order according to `perm`,
/// placing the contiguous packed payload inside a 2 MiB-aligned `AlignedHugeBuffer`.
pub fn reorder_nvfp4_experts(
    experts: &[Nvfp4Tensor],
    perm: &ExpertPermutation,
) -> Result<ReorderedNvfp4Experts, WeightsError> {
    if experts.is_empty() {
        return Err(WeightsError::InvalidExpertLayout(
            "cannot reorder an empty expert slice".to_string(),
        ));
    }
    if experts.len() != perm.num_experts() || perm.physical_to_logical.len() != experts.len() {
        return Err(WeightsError::InvalidExpertLayout(format!(
            "expert count ({}) does not match permutation sizes (l2p={}, p2l={})",
            experts.len(),
            perm.logical_to_physical.len(),
            perm.physical_to_logical.len()
        )));
    }
    if perm.hot_count > experts.len() {
        return Err(WeightsError::InvalidExpertLayout(format!(
            "permutation hot_count ({}) exceeds expert count ({})",
            perm.hot_count,
            experts.len()
        )));
    }
    let mut seen_logical = vec![false; experts.len()];
    for (phys, &logical) in perm.physical_to_logical.iter().enumerate() {
        if logical >= experts.len()
            || seen_logical[logical]
            || perm.logical_to_physical[logical] != phys
        {
            return Err(WeightsError::InvalidExpertLayout(format!(
                "permutation is not a valid bijection at physical slot {phys} -> logical {logical}"
            )));
        }
        seen_logical[logical] = true;
    }

    let rows_per_expert = experts[0].rows;
    let cols_per_expert = experts[0].cols;
    let packed_bytes_per_expert = experts[0].packed.len();
    let scales_per_expert = experts[0].block_scales.len();

    for (idx, expert) in experts.iter().enumerate() {
        if expert.rows != rows_per_expert
            || expert.cols != cols_per_expert
            || expert.packed.len() != packed_bytes_per_expert
            || expert.block_scales.len() != scales_per_expert
        {
            return Err(WeightsError::ShapeMismatch(format!(
                "expert {idx} shape ({}x{}, packed={}, scales={}) does not match expert 0 ({}x{}, packed={}, scales={})",
                expert.rows,
                expert.cols,
                expert.packed.len(),
                expert.block_scales.len(),
                rows_per_expert,
                cols_per_expert,
                packed_bytes_per_expert,
                scales_per_expert
            )));
        }
    }

    let total_packed_bytes = experts
        .len()
        .checked_mul(packed_bytes_per_expert)
        .ok_or_else(|| {
            WeightsError::InvalidExpertLayout("reordered packed expert size overflow".to_string())
        })?;
    let total_scales = experts
        .len()
        .checked_mul(scales_per_expert)
        .ok_or_else(|| {
            WeightsError::InvalidExpertLayout("reordered expert scale count overflow".to_string())
        })?;

    let mut packed_weights = AlignedHugeBuffer::new_zeroed(total_packed_bytes)?;
    let mut block_scales = Vec::with_capacity(total_scales);
    let mut tensor_scales = Vec::with_capacity(experts.len());

    for (phys, &logical) in perm.physical_to_logical.iter().enumerate() {
        let src = experts.get(logical).ok_or_else(|| {
            WeightsError::InvalidExpertLayout(format!(
                "permutation maps physical slot {phys} to out-of-bounds logical expert {logical}"
            ))
        })?;
        let dst_start = phys * packed_bytes_per_expert;
        packed_weights[dst_start..dst_start + packed_bytes_per_expert]
            .copy_from_slice(&src.packed);
        block_scales.extend_from_slice(&src.block_scales);
        tensor_scales.push(src.tensor_scale);
    }

    Ok(ReorderedNvfp4Experts {
        packed_weights,
        block_scales,
        tensor_scales,
        rows_per_expert,
        cols_per_expert,
        packed_bytes_per_expert,
        scales_per_expert,
        permutation: perm.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracker_reset_and_bounds_checks() {
        let mut tracker = ExpertFrequencyTracker::single_layer(8).unwrap();
        tracker.record(0, 3).unwrap();
        tracker.record_batch(0, &[3, 7, 7]).unwrap();
        assert_eq!(tracker.total_activations(0).unwrap(), 4);
        assert!(tracker.record(1, 0).is_err());
        assert!(tracker.record(0, 8).is_err());

        tracker.reset();
        assert_eq!(tracker.total_activations(0).unwrap(), 0);

        let id = ExpertPermutation::identity(4).unwrap();
        assert_eq!(id.logical_to_physical, vec![0, 1, 2, 3]);
        assert_eq!(id.physical_to_logical, vec![0, 1, 2, 3]);
        assert!(!id.is_hot(0));
    }

    #[test]
    fn reorder_rejects_corrupted_non_bijective_permutation_without_panicking() {
        let e0 = Nvfp4Tensor::pack_f32(&[0.5; 16], 1, 16).unwrap();
        let e1 = Nvfp4Tensor::pack_f32(&[-0.5; 16], 1, 16).unwrap();

        // Mismatched physical_to_logical length (would previously panic on slice copy)
        let bad_len_perm = ExpertPermutation {
            logical_to_physical: vec![0, 1],
            physical_to_logical: vec![0, 1, 0],
            hot_count: 1,
        };
        assert!(reorder_nvfp4_experts(&[e0.clone(), e1.clone()], &bad_len_perm).is_err());

        // Duplicate logical index (non-bijective)
        let dup_perm = ExpertPermutation {
            logical_to_physical: vec![0, 0],
            physical_to_logical: vec![0, 0],
            hot_count: 1,
        };
        assert!(reorder_nvfp4_experts(&[e0, e1], &dup_perm).is_err());
    }
}
