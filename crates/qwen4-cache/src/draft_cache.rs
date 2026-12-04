use crate::CacheError;
use qwen4_core::DFlash2Config;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::ops::Range;

/// Result of appending one token into a DFlash2 sliding-window ring buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DraftSlotWrite {
    pub logical_pos: usize,
    pub ring_slot: usize,
    pub byte_offset: u64,
    pub evicted_logical_pos: Option<usize>,
}

/// DFlash2 per-stream ring-buffer KV cache strictly bounded to `sliding_window` (2,048 tokens = 10 MiB).
#[derive(Debug, Clone)]
pub struct DFlash2StreamCache {
    config: DFlash2Config,
    total_tokens_seen: usize,
    valid_len: usize,
    write_cursor: usize,
    slots: Vec<Option<(usize, u32)>>,
}

impl DFlash2StreamCache {
    pub fn new(config: DFlash2Config) -> Result<Self, CacheError> {
        if config.sliding_window == 0 {
            return Err(CacheError::InvalidConfig(
                "DFlash2 sliding_window must be greater than 0".into(),
            ));
        }
        let window = config.sliding_window;
        Ok(Self {
            config,
            total_tokens_seen: 0,
            valid_len: 0,
            write_cursor: 0,
            slots: vec![None; window],
        })
    }

    pub fn sliding_window(&self) -> usize {
        self.config.sliding_window
    }

    /// Fixed byte allocation for this stream; strictly equals `sliding_window * kv_bytes_per_token` (10 MiB).
    pub fn allocated_bytes(&self) -> usize {
        self.config.kv_bytes_per_stream()
    }

    pub fn total_tokens_seen(&self) -> usize {
        self.total_tokens_seen
    }

    /// Number of valid tokens currently held in the ring buffer (`<= sliding_window`).
    pub fn valid_len(&self) -> usize {
        self.valid_len
    }

    /// Logical token range `[start..end)` currently retained in the ring buffer.
    pub fn window_range(&self) -> Range<usize> {
        (self.total_tokens_seen - self.valid_len)..self.total_tokens_seen
    }

    /// Maps a logical token position to its physical ring slot (`0..sliding_window`), or `None` if evicted.
    pub fn logical_to_ring_slot(&self, logical_pos: usize) -> Option<usize> {
        if !self.window_range().contains(&logical_pos) {
            return None;
        }
        Some(logical_pos % self.config.sliding_window)
    }

    pub fn token_at_logical_pos(&self, logical_pos: usize) -> Option<u32> {
        let slot = self.logical_to_ring_slot(logical_pos)?;
        let (stored_pos, token_id) = self.slots[slot]?;
        if stored_pos == logical_pos {
            Some(token_id)
        } else {
            None
        }
    }

    /// Appends one token at the next logical position, wrapping around at `sliding_window`.
    pub fn append_token(&mut self, token_id: u32) -> DraftSlotWrite {
        let window = self.config.sliding_window;
        let logical_pos = self.total_tokens_seen;
        let ring_slot = self.write_cursor;
        let byte_offset = (ring_slot * self.config.kv_bytes_per_token()) as u64;
        let evicted_logical_pos = if self.valid_len == window {
            self.slots[ring_slot].map(|(pos, _)| pos)
        } else {
            None
        };

        self.slots[ring_slot] = Some((logical_pos, token_id));
        self.total_tokens_seen += 1;
        self.write_cursor = (self.write_cursor + 1) % window;
        if self.valid_len < window {
            self.valid_len += 1;
        }

        DraftSlotWrite {
            logical_pos,
            ring_slot,
            byte_offset,
            evicted_logical_pos,
        }
    }

    /// Appends a batch of tokens sequentially.
    pub fn append_tokens(&mut self, token_ids: &[u32]) -> Vec<DraftSlotWrite> {
        token_ids.iter().map(|&t| self.append_token(t)).collect()
    }

    /// Rolls back speculative draft tokens to `target_logical_len` without reallocating or corrupting retained history.
    pub fn rollback_to(&mut self, target_logical_len: usize) -> Result<(), CacheError> {
        let window_start = self.total_tokens_seen - self.valid_len;
        if target_logical_len < window_start || target_logical_len > self.total_tokens_seen {
            return Err(CacheError::InvalidDraftRollback {
                target: target_logical_len,
                window_start,
                current_len: self.total_tokens_seen,
            });
        }
        let window = self.config.sliding_window;
        for pos in target_logical_len..self.total_tokens_seen {
            self.slots[pos % window] = None;
        }
        self.total_tokens_seen = target_logical_len;
        self.valid_len = target_logical_len - window_start;
        self.write_cursor = target_logical_len % window;
        Ok(())
    }
}

/// Multi-stream pool managing bounded 10 MiB DFlash2 ring-buffer caches across concurrent requests.
#[derive(Debug)]
pub struct DFlash2CachePool {
    config: DFlash2Config,
    max_streams: usize,
    streams: HashMap<u64, DFlash2StreamCache>,
}

impl DFlash2CachePool {
    pub fn new(config: DFlash2Config, max_streams: usize) -> Result<Self, CacheError> {
        if config.sliding_window == 0 || max_streams == 0 {
            return Err(CacheError::InvalidConfig(
                "sliding_window and max_streams must be greater than 0".into(),
            ));
        }
        Ok(Self {
            config,
            max_streams,
            streams: HashMap::with_capacity(max_streams),
        })
    }

    pub fn allocate_stream(
        &mut self,
        stream_id: u64,
    ) -> Result<&mut DFlash2StreamCache, CacheError> {
        if self.streams.contains_key(&stream_id) {
            return Err(CacheError::InvalidConfig(format!(
                "DFlash2 stream {stream_id} already exists"
            )));
        }
        if self.streams.len() >= self.max_streams {
            return Err(CacheError::OutOfDraftStreams {
                max_streams: self.max_streams,
            });
        }
        let cache = DFlash2StreamCache::new(self.config.clone())?;
        Ok(self.streams.entry(stream_id).or_insert(cache))
    }

    pub fn get_stream(&self, stream_id: u64) -> Option<&DFlash2StreamCache> {
        self.streams.get(&stream_id)
    }

    pub fn get_stream_mut(&mut self, stream_id: u64) -> Option<&mut DFlash2StreamCache> {
        self.streams.get_mut(&stream_id)
    }

    pub fn release_stream(&mut self, stream_id: u64) -> Result<(), CacheError> {
        self.streams
            .remove(&stream_id)
            .map(|_| ())
            .ok_or(CacheError::DraftStreamNotFound(stream_id))
    }

    pub fn active_streams(&self) -> usize {
        self.streams.len()
    }

    pub fn max_streams(&self) -> usize {
        self.max_streams
    }

    pub fn total_memory_bytes(&self) -> usize {
        self.max_streams * self.config.kv_bytes_per_stream()
    }

    pub fn used_memory_bytes(&self) -> usize {
        self.active_streams() * self.config.kv_bytes_per_stream()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dflash2_ring_buffer_wraparound_strictly_capped_at_2048_tokens() {
        let cfg = DFlash2Config::default();
        let mut cache = DFlash2StreamCache::new(cfg).unwrap();

        assert_eq!(cache.sliding_window(), 2048);
        assert_eq!(cache.allocated_bytes(), 10 * 1024 * 1024);

        // Push 5,000 tokens (well past 2,048 sliding window, simulating long target context)
        for tok in 0..5_000u32 {
            let write = cache.append_token(tok);
            assert_eq!(write.logical_pos, tok as usize);
            assert_eq!(write.ring_slot, (tok as usize) % 2048);
            assert_eq!(write.byte_offset, ((tok as usize % 2048) * 5_120) as u64);
            if tok < 2048 {
                assert_eq!(write.evicted_logical_pos, None);
            } else {
                assert_eq!(write.evicted_logical_pos, Some((tok - 2048) as usize));
            }
        }

        // Memory strictly never grows beyond 10 MiB / 2,048 tokens
        assert_eq!(cache.allocated_bytes(), 10 * 1024 * 1024);
        assert_eq!(cache.total_tokens_seen(), 5_000);
        assert_eq!(cache.valid_len(), 2048);
        assert_eq!(cache.window_range(), 2952..5000);

        // Old evicted positions return None; retained positions map accurately
        assert_eq!(cache.logical_to_ring_slot(0), None);
        assert_eq!(cache.logical_to_ring_slot(2951), None);
        assert_eq!(cache.logical_to_ring_slot(2952), Some(2952 % 2048));
        assert_eq!(cache.token_at_logical_pos(2952), Some(2952));
        assert_eq!(cache.token_at_logical_pos(4999), Some(4999));

        // Speculative rollback of 8 rejected draft tokens
        cache.rollback_to(4992).unwrap();
        assert_eq!(cache.total_tokens_seen(), 4992);
        assert_eq!(cache.valid_len(), 2040);
        assert_eq!(cache.window_range(), 2952..4992);
        assert_eq!(cache.token_at_logical_pos(4991), Some(4991));
        assert_eq!(cache.token_at_logical_pos(4992), None);

        // Cannot roll back before the retained window start
        assert!(matches!(
            cache.rollback_to(2900),
            Err(CacheError::InvalidDraftRollback { .. })
        ));
    }

    #[test]
    fn dflash2_pool_enforces_stream_cap_and_exact_budget() {
        let mut pool = DFlash2CachePool::new(DFlash2Config::default(), 2).unwrap();
        assert_eq!(pool.total_memory_bytes(), 20 * 1024 * 1024);
        assert_eq!(pool.used_memory_bytes(), 0);

        pool.allocate_stream(1).unwrap();
        pool.allocate_stream(2).unwrap();
        assert_eq!(pool.used_memory_bytes(), 20 * 1024 * 1024);
        assert_eq!(
            pool.allocate_stream(3).unwrap_err(),
            CacheError::OutOfDraftStreams { max_streams: 2 }
        );

        pool.release_stream(1).unwrap();
        assert_eq!(pool.used_memory_bytes(), 10 * 1024 * 1024);
    }
}
