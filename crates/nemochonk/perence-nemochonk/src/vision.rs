use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Mutex, mpsc as std_mpsc};
use std::time::Duration;

use anyhow::{Result, bail};

use nemochonk_core::{HIDDEN_SIZE, PromptImageEmbeds, VisionImageSpan};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedVisionImage {
    pub span: VisionImageSpan,
    pub embeds_bf16_u16: Vec<u16>,
}

pub struct VisionEmbedLruCache {
    capacity: usize,
    entries: VecDeque<(String, EncodedVisionImage)>,
}

impl VisionEmbedLruCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: VecDeque::with_capacity(capacity.max(1)),
        }
    }

    pub fn get(&mut self, url: &str) -> Option<EncodedVisionImage> {
        let pos = self.entries.iter().position(|(k, _)| k == url)?;
        let entry = self.entries.remove(pos)?;
        let val = entry.1.clone();
        self.entries.push_back(entry);
        Some(val)
    }

    pub fn insert(&mut self, url: &str, val: EncodedVisionImage) {
        if let Some(pos) = self.entries.iter().position(|(k, _)| k == url) {
            self.entries.remove(pos);
        }
        while self.entries.len() >= self.capacity {
            self.entries.pop_front();
        }
        self.entries.push_back((url.to_string(), val));
    }
}

pub struct VisionEncoderClient {
    io: Mutex<(Child, ChildStdin, BufReader<ChildStdout>)>,
    cache: Mutex<VisionEmbedLruCache>,
}

impl VisionEncoderClient {
    pub fn spawn(python_bin: &Path, worker_script: &Path, weights_path: &Path) -> Result<Self> {
        let mut child = Command::new(python_bin)
            .arg(worker_script)
            .arg(weights_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| anyhow::anyhow!("vision worker missing stdin"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| anyhow::anyhow!("vision worker missing stdout"))?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| anyhow::anyhow!("vision worker missing stderr"))?;

        let (ready_tx, ready_rx) = std_mpsc::channel::<bool>();
        std::thread::spawn(move || {
            let mut tx_opt = Some(ready_tx);
            let reader = BufReader::new(stderr);
            for line in reader.lines().map_while(Result::ok) {
                eprintln!("{line}");
                if line.contains("PIXTRAL_VISION_READY:")
                    && let Some(tx) = tx_opt.take()
                {
                    let _ = tx.send(true);
                }
            }
            if let Some(tx) = tx_opt.take() {
                let _ = tx.send(false);
            }
        });

        match ready_rx.recv_timeout(Duration::from_secs(60)) {
            Ok(true) => Ok(Self {
                io: Mutex::new((child, stdin, BufReader::new(stdout))),
                cache: Mutex::new(VisionEmbedLruCache::new(32)),
            }),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                bail!(
                    "Pixtral vision worker failed to emit PIXTRAL_VISION_READY within 60s (python={})",
                    python_bin.display()
                );
            }
        }
    }

    pub fn encode_image_url(&self, url: &str) -> Result<EncodedVisionImage> {
        if let Ok(mut cache) = self.cache.lock()
            && let Some(hit) = cache.get(url)
        {
            return Ok(hit);
        }
        let mut guard = self
            .io
            .lock()
            .map_err(|_| anyhow::anyhow!("vision worker mutex poisoned"))?;
        if let Ok(mut cache) = self.cache.lock()
            && let Some(hit) = cache.get(url)
        {
            return Ok(hit);
        }
        let line = serde_json::json!({ "url": url }).to_string();
        guard.1.write_all(line.as_bytes())?;
        guard.1.write_all(b"\n")?;
        guard.1.flush()?;

        let mut hdr = [0u8; 12];
        guard.2.read_exact(&mut hdr)?;
        let status = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
        let mh = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
        let mw = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
        if status != 0 || mh == 0 || mw == 0 || mh > 64 || mw > 64 {
            bail!("vision encoder failed for image URL (status={status}, mh={mh}, mw={mw})");
        }
        let n_u16 = mh * mw * HIDDEN_SIZE;
        let mut raw = vec![0u8; n_u16 * 2];
        guard.2.read_exact(&mut raw)?;
        let embeds_bf16_u16: Vec<u16> = raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let encoded = EncodedVisionImage {
            span: VisionImageSpan {
                merged_h: mh,
                merged_w: mw,
            },
            embeds_bf16_u16,
        };
        if let Ok(mut cache) = self.cache.lock() {
            cache.insert(url, encoded.clone());
        }
        Ok(encoded)
    }

    pub fn encode_all(&self, urls: &[String]) -> Result<Vec<EncodedVisionImage>> {
        let mut out = Vec::with_capacity(urls.len());
        for url in urls {
            out.push(self.encode_image_url(url)?);
        }
        Ok(out)
    }
}

impl Drop for VisionEncoderClient {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.io.lock() {
            let _ = guard.0.kill();
            let _ = guard.0.wait();
        }
    }
}

pub fn assemble_prompt_embeds(
    encoded: &[EncodedVisionImage],
    img_positions: &[usize],
) -> Result<PromptImageEmbeds> {
    let total_rows: usize = encoded
        .iter()
        .map(|e| e.span.merged_h * e.span.merged_w)
        .sum();
    if total_rows != img_positions.len() {
        bail!(
            "vision embedding row count {total_rows} != img_positions len {}",
            img_positions.len()
        );
    }
    let mut rows = Vec::with_capacity(total_rows * HIDDEN_SIZE);
    for img in encoded {
        let expected = img.span.merged_h * img.span.merged_w * HIDDEN_SIZE;
        if img.embeds_bf16_u16.len() != expected {
            bail!(
                "encoded image payload len {} != expected {expected}",
                img.embeds_bf16_u16.len()
            );
        }
        rows.extend_from_slice(&img.embeds_bf16_u16);
    }
    Ok(PromptImageEmbeds::new(img_positions.to_vec(), rows)?)
}

pub fn resolve_vision_python(explicit: Option<&Path>) -> PathBuf {
    if let Some(p) = explicit {
        return p.to_path_buf();
    }
    if let Ok(env_p) = std::env::var("PERENCE_VISION_PYTHON")
        && !env_p.trim().is_empty()
    {
        return PathBuf::from(env_p.trim());
    }
    PathBuf::from("python3")
}

pub fn resolve_vision_weights(ncbin_path: &Path, explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return p.exists().then(|| p.to_path_buf());
    }
    if let Ok(env_p) = std::env::var("PERENCE_VISION_WEIGHTS")
        && !env_p.trim().is_empty()
    {
        let p = PathBuf::from(env_p.trim());
        return p.exists().then_some(p);
    }
    let sibling = ncbin_path.with_file_name("vision_encoder.safetensors");
    if sibling.exists() {
        return Some(sibling);
    }
    let parent_sibling = ncbin_path
        .parent()
        .and_then(Path::parent)
        .map(|d| d.join("vision_encoder.safetensors"));
    parent_sibling.filter(|p| p.exists())
}

pub fn resolve_vision_worker(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return p.exists().then(|| p.to_path_buf());
    }
    if let Ok(env_p) = std::env::var("PERENCE_VISION_WORKER")
        && !env_p.trim().is_empty()
    {
        let p = PathBuf::from(env_p.trim());
        return p.exists().then_some(p);
    }
    let manifest_rel = Path::new(env!("CARGO_MANIFEST_DIR")).join("../scripts/vision_encoder_worker.py");
    if manifest_rel.exists() {
        return Some(manifest_rel);
    }
    let cwd_rel = PathBuf::from("scripts/vision_encoder_worker.py");
    cwd_rel.exists().then_some(cwd_rel)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_img(tag: u16, mh: usize, mw: usize) -> EncodedVisionImage {
        EncodedVisionImage {
            span: VisionImageSpan {
                merged_h: mh,
                merged_w: mw,
            },
            embeds_bf16_u16: vec![tag; mh * mw * HIDDEN_SIZE],
        }
    }

    #[test]
    fn lru_cache_evicts_oldest_and_refreshes_hits() {
        let mut cache = VisionEmbedLruCache::new(2);
        cache.insert("a", fake_img(1, 1, 1));
        cache.insert("b", fake_img(2, 1, 1));
        assert_eq!(cache.get("a").unwrap().embeds_bf16_u16[0], 1);
        cache.insert("c", fake_img(3, 1, 1));
        assert!(cache.get("b").is_none());
        assert_eq!(cache.get("a").unwrap().embeds_bf16_u16[0], 1);
        assert_eq!(cache.get("c").unwrap().embeds_bf16_u16[0], 3);
    }

    #[test]
    fn assemble_prompt_embeds_packs_rows_and_checks_counts() {
        let enc = [fake_img(7, 1, 2), fake_img(9, 1, 1)];
        let packed = assemble_prompt_embeds(&enc, &[10, 11, 20]).unwrap();
        assert_eq!(packed.len(), 3);
        assert_eq!(packed.first_pos(), Some(10));
        let ch = packed.slice_range(10, 21).unwrap();
        assert_eq!(ch.positions, vec![0, 1, 10]);
        assert_eq!(ch.rows_bf16[0], 7);
        assert_eq!(ch.rows_bf16[HIDDEN_SIZE], 7);
        assert_eq!(ch.rows_bf16[2 * HIDDEN_SIZE], 9);
        assert!(assemble_prompt_embeds(&enc, &[10, 11]).is_err());
    }

    #[test]
    fn resolve_vision_weights_checks_sibling_and_tp_parent() {
        let dir = std::env::temp_dir().join(format!("nc-vis-test-{}", std::process::id()));
        let sub = dir.join("tp2-full-sharded");
        std::fs::create_dir_all(&sub).unwrap();
        let weights = dir.join("vision_encoder.safetensors");
        std::fs::write(&weights, b"ok").unwrap();
        let ncbin = sub.join("rank0.ncbin");
        assert_eq!(resolve_vision_weights(&ncbin, None).as_deref(), Some(weights.as_path()));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
