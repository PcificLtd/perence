use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rtx5090KernelTuning {
    pub max_spec_k_single_stream: usize,
}

impl Default for Rtx5090KernelTuning {
    fn default() -> Self {
        Self::for_rtx5090()
    }
}

impl Rtx5090KernelTuning {
    pub fn for_rtx5090() -> Self {
        Self {
            max_spec_k_single_stream: 16,
        }
    }
}
