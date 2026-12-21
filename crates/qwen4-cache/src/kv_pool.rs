use crate::CacheError;
use qwen4_core::{DEFAULT_PAGE_SIZE, DType, KvCacheDType, LayerKind, Qwen4Config};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct KvPageId(pub u32);

pub fn validate_kv_dtype(dtype: DType) -> Result<KvCacheDType, CacheError> {
    match dtype {
        DType::BF16 => Ok(KvCacheDType::BF16),
        DType::FP8E4M3 => Ok(KvCacheDType::FP8E4M3),
        other => Err(CacheError::UnsupportedKvDtype(other)),
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvPoolConfig {
    pub capacity_tokens: usize,
    pub page_size: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub kv_dtype: KvCacheDType,
    pub full_attention_layers: Vec<usize>,
}

impl KvPoolConfig {
    pub fn from_qwen4_config(config: &Qwen4Config) -> Result<Self, CacheError> {
        Self::from_qwen4_config_with_page_size(config, DEFAULT_PAGE_SIZE)
    }

    pub fn from_qwen4_config_with_page_size(
        config: &Qwen4Config,
        page_size: usize,
    ) -> Result<Self, CacheError> {
        if page_size == 0 {
            return Err(CacheError::InvalidConfig(
                "page_size must be greater than 0".into(),
            ));
        }
        if config.max_context_tokens == 0 {
            return Err(CacheError::InvalidConfig(
                "max_context_tokens must be greater than 0".into(),
            ));
        }
        if config.num_key_value_heads == 0 || config.head_dim == 0 {
            return Err(CacheError::InvalidConfig(
                "num_key_value_heads and head_dim must be greater than 0".into(),
            ));
        }
        let full_attention_layers: Vec<usize> = (0..config.num_hidden_layers)
            .filter(|&i| config.layer_kind(i) == LayerKind::FullAttention)
            .collect();
        if full_attention_layers.is_empty() {
            return Err(CacheError::InvalidConfig(
                "model config has zero full-attention layers".into(),
            ));
        }
        Ok(Self {
            capacity_tokens: config.max_context_tokens,
            page_size,
            num_kv_heads: config.num_key_value_heads,
            head_dim: config.head_dim,
            kv_dtype: config.kv_cache_dtype,
            full_attention_layers,
        })
    }

    pub fn total_pages(&self) -> usize {
        self.capacity_tokens.div_ceil(self.page_size)
    }

    pub fn bytes_per_page_per_layer(&self) -> usize {
        let per_vec_bytes = match self.kv_dtype {
            KvCacheDType::FP8E4M3 => self.num_kv_heads * self.head_dim + self.num_kv_heads * 4,
            KvCacheDType::BF16 => self.num_kv_heads * self.head_dim * 2,
        };
        2 * per_vec_bytes * self.page_size
    }

    pub fn bytes_per_page_total(&self) -> usize {
        self.bytes_per_page_per_layer() * self.full_attention_layers.len()
    }

    pub fn layer_stride_bytes(&self) -> usize {
        self.bytes_per_page_per_layer() * self.total_pages()
    }

    pub fn total_memory_bytes(&self) -> usize {
        self.layer_stride_bytes() * self.full_attention_layers.len()
    }
}

#[derive(Debug)]
pub struct KvPagePool {
    config: KvPoolConfig,
    free_list: VecDeque<KvPageId>,
    refcounts: Vec<u32>,
    used_pages: usize,
    layer_to_slot: HashMap<usize, usize>,
}

impl KvPagePool {
    pub fn new(config: KvPoolConfig) -> Result<Self, CacheError> {
        if config.page_size == 0 || config.capacity_tokens == 0 {
            return Err(CacheError::InvalidConfig(
                "page_size and capacity_tokens must be non-zero".into(),
            ));
        }
        if config.full_attention_layers.is_empty() {
            return Err(CacheError::InvalidConfig(
                "full_attention_layers cannot be empty".into(),
            ));
        }
        let total_pages = config.total_pages();
        if total_pages > u32::MAX as usize {
            return Err(CacheError::InvalidConfig(
                "total_pages exceeds u32::MAX".into(),
            ));
        }
        let mut layer_to_slot = HashMap::with_capacity(config.full_attention_layers.len());
        for (slot, &layer_idx) in config.full_attention_layers.iter().enumerate() {
            if layer_to_slot.insert(layer_idx, slot).is_some() {
                return Err(CacheError::InvalidConfig(format!(
                    "duplicate full-attention layer index {layer_idx}"
                )));
            }
        }
        let free_list = (0..total_pages as u32).map(KvPageId).collect();
        Ok(Self {
            config,
            free_list,
            refcounts: vec![0; total_pages],
            used_pages: 0,
            layer_to_slot,
        })
    }

    pub fn from_qwen4_config(config: &Qwen4Config) -> Result<Self, CacheError> {
        let pool_cfg = KvPoolConfig::from_qwen4_config(config)?;
        Self::new(pool_cfg)
    }

    pub fn config(&self) -> &KvPoolConfig {
        &self.config
    }

    pub fn kv_dtype(&self) -> KvCacheDType {
        self.config.kv_dtype
    }

    pub fn page_size(&self) -> usize {
        self.config.page_size
    }

    pub fn total_pages(&self) -> usize {
        self.refcounts.len()
    }

    pub fn free_pages(&self) -> usize {
        self.free_list.len()
    }

    pub fn used_pages(&self) -> usize {
        self.used_pages
    }

    pub fn total_memory_bytes(&self) -> usize {
        self.config.total_memory_bytes()
    }

    pub fn used_memory_bytes(&self) -> usize {
        self.used_pages * self.config.bytes_per_page_total()
    }

    pub fn free_memory_bytes(&self) -> usize {
        self.free_pages() * self.config.bytes_per_page_total()
    }

    pub fn pressure(&self) -> f64 {
        self.used_pages as f64 / self.total_pages() as f64
    }

    pub fn full_attention_layers(&self) -> &[usize] {
        &self.config.full_attention_layers
    }

    pub fn full_layer_slot(&self, model_layer_idx: usize) -> Result<usize, CacheError> {
        self.layer_to_slot
            .get(&model_layer_idx)
            .copied()
            .ok_or(CacheError::NotFullAttentionLayer(model_layer_idx))
    }

    pub fn page_layer_byte_offset(
        &self,
        model_layer_idx: usize,
        page_id: KvPageId,
    ) -> Result<u64, CacheError> {
        let page_idx = page_id.0 as usize;
        if page_idx >= self.refcounts.len() {
            return Err(CacheError::InvalidKvPage(page_id.0));
        }
        let slot = self.full_layer_slot(model_layer_idx)?;
        let layer_base = slot * self.config.layer_stride_bytes();
        let page_offset = page_idx * self.config.bytes_per_page_per_layer();
        Ok((layer_base + page_offset) as u64)
    }

    pub fn allocate_page(&mut self) -> Result<KvPageId, CacheError> {
        let page_id = self.free_list.pop_front().ok_or(CacheError::OutOfKvPages {
            requested: 1,
            available: 0,
        })?;
        self.refcounts[page_id.0 as usize] = 1;
        self.used_pages += 1;
        Ok(page_id)
    }

    pub fn allocate_pages(&mut self, count: usize) -> Result<Vec<KvPageId>, CacheError> {
        if count > self.free_list.len() {
            return Err(CacheError::OutOfKvPages {
                requested: count,
                available: self.free_list.len(),
            });
        }
        let mut pages = Vec::with_capacity(count);
        for _ in 0..count {
            let page_id = self.free_list.pop_front().ok_or(CacheError::OutOfKvPages {
                requested: count,
                available: self.free_list.len(),
            })?;
            self.refcounts[page_id.0 as usize] = 1;
            self.used_pages += 1;
            pages.push(page_id);
        }
        Ok(pages)
    }

    pub fn retain(&mut self, page_id: KvPageId) -> Result<u32, CacheError> {
        let rc = self
            .refcounts
            .get_mut(page_id.0 as usize)
            .ok_or(CacheError::InvalidKvPage(page_id.0))?;
        if *rc == 0 {
            return Err(CacheError::InvalidKvPage(page_id.0));
        }
        *rc = rc
            .checked_add(1)
            .ok_or_else(|| CacheError::InvalidConfig("KV page refcount overflow".into()))?;
        Ok(*rc)
    }

    pub fn release(&mut self, page_id: KvPageId) -> Result<u32, CacheError> {
        let rc = self
            .refcounts
            .get_mut(page_id.0 as usize)
            .ok_or(CacheError::InvalidKvPage(page_id.0))?;
        if *rc == 0 {
            return Err(CacheError::InvalidKvPage(page_id.0));
        }
        *rc -= 1;
        let remaining = *rc;
        if remaining == 0 {
            self.used_pages -= 1;
            self.free_list.push_back(page_id);
        }
        Ok(remaining)
    }

    pub fn release_many(&mut self, page_ids: &[KvPageId]) -> Result<usize, CacheError> {
        let mut freed = 0;
        for &page_id in page_ids {
            if self.release(page_id)? == 0 {
                freed += 1;
            }
        }
        Ok(freed)
    }

    pub fn refcount(&self, page_id: KvPageId) -> Result<u32, CacheError> {
        self.refcounts
            .get(page_id.0 as usize)
            .copied()
            .ok_or(CacheError::InvalidKvPage(page_id.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_four_bit_and_non_kv_dtypes() {
        assert_eq!(validate_kv_dtype(DType::BF16), Ok(KvCacheDType::BF16));
        assert_eq!(validate_kv_dtype(DType::FP8E4M3), Ok(KvCacheDType::FP8E4M3));
        assert_eq!(
            validate_kv_dtype(DType::NVFP4),
            Err(CacheError::UnsupportedKvDtype(DType::NVFP4))
        );
        assert_eq!(
            validate_kv_dtype(DType::F32),
            Err(CacheError::UnsupportedKvDtype(DType::F32))
        );
        assert_eq!(
            validate_kv_dtype(DType::U8),
            Err(CacheError::UnsupportedKvDtype(DType::U8))
        );
        assert_eq!(
            validate_kv_dtype(DType::I64),
            Err(CacheError::UnsupportedKvDtype(DType::I64))
        );
    }

    #[test]
    fn qwen4_300k_budget_math_bf16_and_fp8() {
        let fp8_cfg = Qwen4Config::qwen4_35b_a3b();
        let fp8_pool = KvPagePool::from_qwen4_config(&fp8_cfg).unwrap();
        assert_eq!(fp8_pool.total_pages(), 18_750);
        assert_eq!(fp8_pool.page_size(), 16);
        assert_eq!(fp8_pool.kv_dtype(), KvCacheDType::FP8E4M3);
        assert_eq!(
            fp8_pool.full_attention_layers(),
            &[3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
        );
        assert_eq!(fp8_pool.config().bytes_per_page_per_layer(), 16_640);
        assert_eq!(fp8_pool.config().bytes_per_page_total(), 166_400);
        assert_eq!(
            fp8_pool.config().bytes_per_page_total(),
            crate::paged_slot_pool::kv_page_bytes(KvCacheDType::FP8E4M3)
        );
        assert_eq!(fp8_pool.total_memory_bytes(), 3_120_000_000);
        assert_eq!(fp8_pool.free_memory_bytes(), 3_120_000_000);
        assert_eq!(fp8_pool.used_memory_bytes(), 0);

        let mut bf16_cfg = Qwen4Config::qwen4_35b_a3b();
        bf16_cfg.kv_cache_dtype = KvCacheDType::BF16;
        let bf16_pool = KvPagePool::from_qwen4_config(&bf16_cfg).unwrap();
        assert_eq!(bf16_pool.total_pages(), 18_750);
        assert_eq!(bf16_pool.kv_dtype(), KvCacheDType::BF16);
        assert_eq!(bf16_pool.config().bytes_per_page_per_layer(), 32_768);
        assert_eq!(bf16_pool.config().bytes_per_page_total(), 327_680);
        assert_eq!(
            bf16_pool.config().bytes_per_page_total(),
            crate::paged_slot_pool::kv_page_bytes(KvCacheDType::BF16)
        );
        assert_eq!(bf16_pool.total_memory_bytes(), 6_144_000_000);
        assert_eq!(bf16_pool.free_memory_bytes(), 6_144_000_000);
    }

    #[test]
    fn allocation_refcount_sharing_and_oom_rejection() {
        let mut cfg = Qwen4Config::qwen4_35b_a3b();
        cfg.max_context_tokens = 64;
        let mut pool = KvPagePool::from_qwen4_config(&cfg).unwrap();
        assert_eq!(pool.total_pages(), 4);

        let p0 = pool.allocate_page().unwrap();
        let p1 = pool.allocate_page().unwrap();
        assert_ne!(p0, p1);
        assert_eq!(pool.used_pages(), 2);
        assert_eq!(pool.free_pages(), 2);
        assert!((pool.pressure() - 0.5).abs() < 1e-9);

        assert!(matches!(
            pool.page_layer_byte_offset(0, p0),
            Err(CacheError::NotFullAttentionLayer(0))
        ));
        let off_l3_p0 = pool.page_layer_byte_offset(3, p0).unwrap();
        let off_l7_p0 = pool.page_layer_byte_offset(7, p0).unwrap();
        assert_eq!(
            off_l7_p0 - off_l3_p0,
            pool.config().layer_stride_bytes() as u64
        );

        assert_eq!(pool.retain(p0).unwrap(), 2);
        assert_eq!(pool.retain(p0).unwrap(), 3);
        assert_eq!(pool.release(p0).unwrap(), 2);
        assert_eq!(pool.release(p0).unwrap(), 1);
        assert_eq!(pool.used_pages(), 2);

        assert_eq!(
            pool.allocate_pages(3),
            Err(CacheError::OutOfKvPages {
                requested: 3,
                available: 2
            })
        );
        assert_eq!(pool.free_pages(), 2);

        let rest = pool.allocate_pages(2).unwrap();
        assert_eq!(rest.len(), 2);
        assert_eq!(pool.free_pages(), 0);
        assert!((pool.pressure() - 1.0).abs() < 1e-9);

        assert_eq!(pool.release(p0).unwrap(), 0);
        assert_eq!(pool.free_pages(), 1);
        assert_eq!(pool.refcount(p0).unwrap(), 0);
    }
}
