use std::fs::File;
#[cfg(target_os = "linux")]
use std::os::fd::AsRawFd;
use std::path::Path;

use memmap2::Mmap;

use crate::WeightsError;
use crate::nvfp4::fp8_e4m3_to_f32;

pub const OS_PAGE_SIZE: usize = 4096;

pub const DEFAULT_TRIM_SLICE_BYTES: usize = 1024 * 1024 * 1024;

const HEAD_PRIMES: [u64; 8] = [
    0x9E37_79B9_7F4A_7C15,
    0xBF58_476D_1CE4_E5B9,
    0x94D0_49BB_1331_11EB,
    0xD6E8_FEB8_6659_FD93,
    0xA076_1D64_78BD_642F,
    0xE703_7ED1_A0B4_28DB,
    0x8EBC_6AF0_9C88_C6E3,
    0x5899_65CC_7537_4CC3,
];

const POS_PRIMES: [u64; 8] = [
    0x517C_C1B7_2722_0A95,
    0x2545_F491_4F6C_DD1D,
    0xC6A4_A793_5BD1_E995,
    0x1B87_3593_E3D7_3C5B,
    0x85EB_CA6B_C2B2_AE35,
    0x27D4_EB2F_1656_67B1,
    0x9FB2_1C65_1E98_DF25,
    0xF135_7AEA_2E62_A9C5,
];

#[derive(Debug, Clone)]
pub struct NgramHasher {
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub num_rows: usize,
}

impl NgramHasher {
    pub fn new(
        ngram_size: usize,
        heads_per_ngram: usize,
        num_rows: usize,
    ) -> Result<Self, WeightsError> {
        if ngram_size == 0 || heads_per_ngram == 0 || num_rows == 0 {
            return Err(WeightsError::InvalidEngramTable(format!(
                "ngram_size ({ngram_size}), heads_per_ngram ({heads_per_ngram}), and num_rows ({num_rows}) must be > 0"
            )));
        }
        Ok(Self {
            ngram_size,
            heads_per_ngram,
            num_rows,
        })
    }

    pub fn hash_ngram(&self, window: &[u32]) -> Vec<usize> {
        let mut indices = Vec::with_capacity(self.heads_per_ngram);
        for head in 0..self.heads_per_ngram {
            let seed = HEAD_PRIMES[head % HEAD_PRIMES.len()]
                .wrapping_mul(((head as u64) << 1).wrapping_add(1));
            let mut acc = seed;
            for (pos, &tok) in window.iter().enumerate() {
                let pos_mul = POS_PRIMES[pos % POS_PRIMES.len()]
                    .wrapping_mul(((pos as u64) << 1).wrapping_add(1));
                acc ^= (tok as u64).wrapping_add(1).wrapping_mul(pos_mul);
                acc = acc.rotate_left(27).wrapping_mul(HEAD_PRIMES[0]);
            }
            acc ^= acc >> 30;
            acc = acc.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            acc ^= acc >> 27;
            acc = acc.wrapping_mul(0x94D0_49BB_1331_11EB);
            acc ^= acc >> 31;
            indices.push((acc % (self.num_rows as u64)) as usize);
        }
        indices
    }

    pub fn hash_sequence(&self, tokens: &[u32]) -> Vec<usize> {
        let mut all_rows = Vec::with_capacity(tokens.len() * self.heads_per_ngram);
        let mut window = vec![0u32; self.ngram_size];
        for i in 0..tokens.len() {
            window.fill(0);
            let avail = (i + 1).min(self.ngram_size);
            let src_start = i + 1 - avail;
            let dst_start = self.ngram_size - avail;
            window[dst_start..].copy_from_slice(&tokens[src_start..=i]);
            all_rows.extend(self.hash_ngram(&window));
        }
        all_rows
    }
}

pub fn pages_for_rows(rows: &[usize], row_bytes: usize, page_size: usize) -> Vec<usize> {
    if rows.is_empty() || row_bytes == 0 || page_size == 0 {
        return Vec::new();
    }
    let mut pages = Vec::with_capacity(rows.len());
    for &row in rows {
        let start_byte = row.saturating_mul(row_bytes);
        let end_byte_inclusive = start_byte.saturating_add(row_bytes - 1);
        let first_page = start_byte / page_size;
        let last_page = end_byte_inclusive / page_size;
        for page in first_page..=last_page {
            pages.push(page);
        }
    }
    pages.sort_unstable();
    pages.dedup();
    pages
}

pub fn coalesce_page_runs(sorted_pages: &[usize]) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let mut iter = sorted_pages.iter().copied();
    let Some(mut run_start) = iter.next() else {
        return runs;
    };
    let mut run_len = 1usize;

    for page in iter {
        if page == run_start + run_len {
            run_len += 1;
        } else {
            runs.push((run_start, run_len));
            run_start = page;
            run_len = 1;
        }
    }
    runs.push((run_start, run_len));
    runs
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefetchStats {
    pub pages_requested: usize,
    pub syscall_runs: usize,
    pub advised_bytes: usize,
    pub platform_supported: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrimStats {
    pub slices_trimmed: usize,
    pub total_bytes_trimmed: usize,
    pub slice_bytes_used: usize,
}

#[derive(Debug)]
pub struct EngramTable {
    #[cfg(target_os = "linux")]
    file: File,
    mmap: Mmap,
    row_bytes: usize,
    num_rows: usize,
}

impl EngramTable {
    pub fn open(path: &Path, row_bytes: usize) -> Result<Self, WeightsError> {
        if row_bytes == 0 {
            return Err(WeightsError::InvalidEngramTable(
                "row_bytes must be > 0".to_string(),
            ));
        }

        let file = File::open(path)?;
        let file_len = usize::try_from(file.metadata()?.len()).map_err(|_| {
            WeightsError::InvalidEngramTable("table file exceeds addressable memory".to_string())
        })?;
        if file_len == 0 || !file_len.is_multiple_of(row_bytes) {
            return Err(WeightsError::InvalidEngramTable(format!(
                "file size {file_len} is not a positive multiple of row_bytes ({row_bytes})"
            )));
        }

        let mmap = unsafe { Mmap::map(&file)? };

        #[cfg(target_os = "linux")]
        if should_advise_hugepage(file_len) {
            unsafe {
                let _ = libc::madvise(
                    mmap.as_ptr() as *mut libc::c_void,
                    mmap.len(),
                    libc::MADV_HUGEPAGE,
                );
            }
        }

        Ok(Self {
            #[cfg(target_os = "linux")]
            file,
            mmap,
            row_bytes,
            num_rows: file_len / row_bytes,
        })
    }

    pub fn num_rows(&self) -> usize {
        self.num_rows
    }

    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    pub fn byte_len(&self) -> usize {
        self.mmap.len()
    }

    pub fn lookup_row(&self, row_idx: usize) -> Result<&[u8], WeightsError> {
        if row_idx >= self.num_rows {
            return Err(WeightsError::InvalidEngramTable(format!(
                "row index {row_idx} out of bounds for table with {} rows",
                self.num_rows
            )));
        }
        let start = row_idx * self.row_bytes;
        Ok(&self.mmap[start..start + self.row_bytes])
    }

    pub fn lookup_row_f32(&self, row_idx: usize, scale: f32) -> Result<Vec<f32>, WeightsError> {
        let raw = self.lookup_row(row_idx)?;
        Ok(raw
            .iter()
            .map(|&b| fp8_e4m3_to_f32(b) * scale)
            .collect())
    }

    pub fn gather_rows(
        &self,
        row_indices: &[usize],
        out: &mut Vec<u8>,
    ) -> Result<(), WeightsError> {
        out.clear();
        out.reserve(row_indices.len().saturating_mul(self.row_bytes));
        for &row_idx in row_indices {
            out.extend_from_slice(self.lookup_row(row_idx)?);
        }
        Ok(())
    }

    pub fn prefetch_rows(&self, rows: &[usize]) -> Result<PrefetchStats, WeightsError> {
        let max_pages = self.mmap.len().div_ceil(OS_PAGE_SIZE);
        let mut pages = pages_for_rows(rows, self.row_bytes, OS_PAGE_SIZE);
        pages.retain(|&p| p < max_pages);
        let runs = coalesce_page_runs(&pages);

        let mut advised_bytes = 0usize;
        for &(start_page, page_count) in &runs {
            let offset = start_page * OS_PAGE_SIZE;
            let len = (page_count * OS_PAGE_SIZE).min(self.mmap.len().saturating_sub(offset));
            advised_bytes += len;

            #[cfg(target_os = "linux")]
            {
                let rc = unsafe {
                    libc::posix_fadvise(
                        self.file.as_raw_fd(),
                        offset as libc::off_t,
                        len as libc::off_t,
                        libc::POSIX_FADV_WILLNEED,
                    )
                };
                if rc != 0 {
                    return Err(WeightsError::SyscallFailed {
                        op: "posix_fadvise(POSIX_FADV_WILLNEED)",
                        errno: rc,
                    });
                }
            }
        }

        Ok(PrefetchStats {
            pages_requested: pages.len(),
            syscall_runs: runs.len(),
            advised_bytes,
            platform_supported: cfg!(target_os = "linux"),
        })
    }

    pub fn trim_rss(&self) -> Result<TrimStats, WeightsError> {
        self.trim_rss_with_slice_bytes(DEFAULT_TRIM_SLICE_BYTES)
    }

    pub fn trim_rss_with_slice_bytes(
        &self,
        slice_bytes: usize,
    ) -> Result<TrimStats, WeightsError> {
        if slice_bytes == 0 {
            return Err(WeightsError::InvalidEngramTable(
                "trim slice_bytes must be > 0".to_string(),
            ));
        }

        let os_page = host_os_page_size();
        let effective_slice = slice_bytes
            .max(os_page)
            .div_ceil(os_page)
            .saturating_mul(os_page);

        let mut offset = 0usize;
        let mut slices_trimmed = 0usize;
        let mut total_bytes_trimmed = 0usize;

        while offset < self.mmap.len() {
            let chunk_len = (self.mmap.len() - offset).min(effective_slice);

            #[cfg(unix)]
            {
                let ptr = unsafe { self.mmap.as_ptr().add(offset) } as *mut libc::c_void;
                let rc = unsafe { libc::madvise(ptr, chunk_len, libc::MADV_DONTNEED) };
                if rc != 0 {
                    let errno = std::io::Error::last_os_error()
                        .raw_os_error()
                        .unwrap_or(rc);
                    return Err(WeightsError::SyscallFailed {
                        op: "madvise(MADV_DONTNEED)",
                        errno,
                    });
                }
            }

            #[cfg(target_os = "linux")]
            {
                let rc = unsafe {
                    libc::posix_fadvise(
                        self.file.as_raw_fd(),
                        offset as libc::off_t,
                        chunk_len as libc::off_t,
                        libc::POSIX_FADV_DONTNEED,
                    )
                };
                if rc != 0 {
                    return Err(WeightsError::SyscallFailed {
                        op: "posix_fadvise(POSIX_FADV_DONTNEED)",
                        errno: rc,
                    });
                }
            }

            offset += chunk_len;
            slices_trimmed += 1;
            total_bytes_trimmed += chunk_len;
        }

        Ok(TrimStats {
            slices_trimmed,
            total_bytes_trimmed,
            slice_bytes_used: effective_slice,
        })
    }
}

pub const fn should_advise_hugepage(len_bytes: usize) -> bool {
    len_bytes >= 2 * 1024 * 1024
}

fn host_os_page_size() -> usize {
    #[cfg(unix)]
    {
        let sz = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if sz > 0 {
            return sz as usize;
        }
    }
    OS_PAGE_SIZE
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pages_for_rows_and_coalesce_handle_empty_and_unsorted_inputs() {
        assert!(pages_for_rows(&[], 2048, OS_PAGE_SIZE).is_empty());
        assert!(coalesce_page_runs(&[]).is_empty());
        assert_eq!(coalesce_page_runs(&[0, 1, 2, 5, 6, 9]), vec![(0, 3), (5, 2), (9, 1)]);
        assert!(NgramHasher::new(0, 8, 100).is_err());
    }

    #[test]
    fn trim_rss_handles_usize_max_slice_bytes_without_overflow() {
        let path = std::env::temp_dir().join(format!(
            "qwen4_engram_overflow_{}.bin",
            std::process::id()
        ));
        std::fs::write(&path, vec![0u8; OS_PAGE_SIZE * 2]).unwrap();
        let table = EngramTable::open(&path, 64).unwrap();
        let stats = table.trim_rss_with_slice_bytes(usize::MAX).unwrap();
        assert_eq!(stats.slices_trimmed, 1);
        assert_eq!(stats.total_bytes_trimmed, OS_PAGE_SIZE * 2);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn engram_hugepage_advice_threshold_matches_2mib_pages() {
        const TWO_MIB: usize = 2 * 1024 * 1024;
        assert!(!should_advise_hugepage(0));
        assert!(!should_advise_hugepage(OS_PAGE_SIZE));
        assert!(!should_advise_hugepage(TWO_MIB - 1));
        assert!(should_advise_hugepage(TWO_MIB));
        assert!(should_advise_hugepage(64 * TWO_MIB));
    }
}
