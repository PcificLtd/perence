use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use aes_gcm::aead::{AeadInPlace, KeyInit};
use aes_gcm::{Aes256Gcm, Key, Nonce, Tag};
use hkdf::Hkdf;
use sha2::Sha256;
use subtle::ConstantTimeEq;
use zeroize::{Zeroize, Zeroizing};

use crate::model_config::KvCacheDType;
use crate::tokenizer::fast_hash_bytes_runtime;

pub const MAX_BLIND_RUN_TTL_SECS: u64 = 300;
const BLIND_CHUNK_BYTES: usize = 256 * 1024;
const CLIENT_SUBKEY_LABEL: &[u8] = b"mg5090-kv-v1";
const OBJECT_KEY_LABEL: &[u8] = b"mg5090-obj-v1";
const CONFIRM_LABEL: &[u8] = b"mg5090-cfm-v1";
const KV_PAGE_MAGIC: &[u8; 8] = b"MGKV0001";
const KV_PAGE_HEADER_BYTES: usize = 8 + 1 + 1 + 2 + 4 + 4 + 4;
const KV_PAGE_OBJ_MASK: u64 = 1u64 << 63;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum BlindKvPageKind {
    TargetSwa = 1,
    DraftSwa = 2,
    GlobalKvPage = 3,
}

impl BlindKvPageKind {
    fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::TargetSwa),
            2 => Some(Self::DraftSwa),
            3 => Some(Self::GlobalKvPage),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlindKvPage {
    pub kind: BlindKvPageKind,
    pub kv_dtype: KvCacheDType,
    pub layer_count: u16,
    pub page_tokens: u32,
    pub payload: Vec<u8>,
    pub scales_f32_le: Vec<u8>,
}

impl BlindKvPage {
    pub fn validate(&self) -> bool {
        if self.layer_count == 0 || self.page_tokens == 0 || self.payload.is_empty() {
            return false;
        }
        match self.kv_dtype {
            KvCacheDType::Fp8E4M3 => {
                !self.scales_f32_le.is_empty() && self.scales_f32_le.len().is_multiple_of(4)
            }
            KvCacheDType::Bf16 => {
                self.scales_f32_le.is_empty() && self.payload.len().is_multiple_of(2)
            }
        }
    }

    fn encode(&self) -> Option<Vec<u8>> {
        if !self.validate() {
            return None;
        }
        let payload_len = u32::try_from(self.payload.len()).ok()?;
        let scales_len = u32::try_from(self.scales_f32_le.len()).ok()?;
        let dtype_tag = match self.kv_dtype {
            KvCacheDType::Fp8E4M3 => 1u8,
            KvCacheDType::Bf16 => 2u8,
        };
        let mut out = Vec::with_capacity(
            KV_PAGE_HEADER_BYTES + self.payload.len() + self.scales_f32_le.len(),
        );
        out.extend_from_slice(KV_PAGE_MAGIC);
        out.push(self.kind as u8);
        out.push(dtype_tag);
        out.extend_from_slice(&self.layer_count.to_le_bytes());
        out.extend_from_slice(&self.page_tokens.to_le_bytes());
        out.extend_from_slice(&payload_len.to_le_bytes());
        out.extend_from_slice(&scales_len.to_le_bytes());
        out.extend_from_slice(&self.payload);
        out.extend_from_slice(&self.scales_f32_le);
        Some(out)
    }

    fn decode(raw: &[u8]) -> Option<Self> {
        if raw.len() < KV_PAGE_HEADER_BYTES || &raw[..8] != KV_PAGE_MAGIC {
            return None;
        }
        let kind = BlindKvPageKind::from_u8(raw[8])?;
        let kv_dtype = match raw[9] {
            1 => KvCacheDType::Fp8E4M3,
            2 => KvCacheDType::Bf16,
            _ => return None,
        };
        let layer_count = u16::from_le_bytes([raw[10], raw[11]]);
        let page_tokens = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]);
        let payload_len = u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]) as usize;
        let scales_len = u32::from_le_bytes([raw[20], raw[21], raw[22], raw[23]]) as usize;
        let expected = KV_PAGE_HEADER_BYTES
            .checked_add(payload_len)?
            .checked_add(scales_len)?;
        if raw.len() != expected {
            return None;
        }
        let p_end = KV_PAGE_HEADER_BYTES + payload_len;
        let page = Self {
            kind,
            kv_dtype,
            layer_count,
            page_tokens,
            payload: raw[KV_PAGE_HEADER_BYTES..p_end].to_vec(),
            scales_f32_le: raw[p_end..expected].to_vec(),
        };
        page.validate().then_some(page)
    }
}

fn chunk_aad(run_key: RunKey, obj_id: u64, chunk_idx: u64) -> [u8; 32] {
    let mut aad = [0u8; 32];
    aad[..8].copy_from_slice(&run_key.tenant_id_hash.to_le_bytes());
    aad[8..16].copy_from_slice(&run_key.run_id_hash.to_le_bytes());
    aad[16..24].copy_from_slice(&obj_id.to_le_bytes());
    aad[24..32].copy_from_slice(&chunk_idx.to_le_bytes());
    aad
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn fill_random(dst: &mut [u8]) -> bool {
    getrandom::getrandom(dst).is_ok()
}

pub fn lock_and_hide_bytes(ptr: *mut u8, len: usize) -> bool {
    #[cfg(target_os = "linux")]
    unsafe {
        if len == 0 || ptr.is_null() {
            return false;
        }
        let ok_dump = libc::madvise(ptr as *mut libc::c_void, len, libc::MADV_DONTDUMP) == 0;
        let _ = libc::mlock(ptr as *const libc::c_void, len);
        return ok_dump;
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptr, len);
        false
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct RunKey {
    pub tenant_id_hash: u64,
    pub run_id_hash: u64,
}

impl RunKey {
    pub fn new(tenant_id: &str, run_id: &str) -> Self {
        Self {
            tenant_id_hash: fast_hash_bytes_runtime(tenant_id.as_bytes()),
            run_id_hash: fast_hash_bytes_runtime(run_id.as_bytes()),
        }
    }
}

struct SealedChunk {
    nonce: [u8; 12],
    tag: [u8; 16],
    ciphertext: Vec<u8>,
}

struct SealedBlob {
    erase_secret: Zeroizing<[u8; 32]>,
    confirm_tag: [u8; 32],
    salt: [u8; 16],
    plain_len: usize,
    expires_at: u64,
    chunks: Vec<SealedChunk>,
}

impl Drop for SealedBlob {
    fn drop(&mut self) {
        self.erase_secret.zeroize();
        self.confirm_tag.zeroize();
    }
}

pub struct RunDeletionFence {
    tombstones: Mutex<HashMap<RunKey, u64>>,
    generations: Mutex<HashMap<RunKey, u64>>,
}

impl Default for RunDeletionFence {
    fn default() -> Self {
        Self::new()
    }
}

impl RunDeletionFence {
    pub fn new() -> Self {
        Self {
            tombstones: Mutex::new(HashMap::new()),
            generations: Mutex::new(HashMap::new()),
        }
    }

    pub fn admit(&self, key: RunKey) -> Option<u64> {
        let now = now_secs();
        let mut tomb = self.tombstones.lock().unwrap();
        if let Some(&until) = tomb.get(&key) {
            if now < until {
                return None;
            }
            tomb.remove(&key);
        }
        let g = *self.generations.lock().unwrap().get(&key).unwrap_or(&0);
        Some(g)
    }

    pub fn can_commit(&self, key: RunKey, admitted_gen: u64) -> bool {
        let now = now_secs();
        let tomb = self.tombstones.lock().unwrap();
        if let Some(&until) = tomb.get(&key)
            && now < until
        {
            return false;
        }
        let cur = *self.generations.lock().unwrap().get(&key).unwrap_or(&0);
        cur == admitted_gen
    }

    pub fn delete_run(&self, key: RunKey, ttl_secs: u64) {
        let now = now_secs();
        let mut gens = self.generations.lock().unwrap();
        let e = gens.entry(key).or_insert(0);
        *e = e.wrapping_add(1);
        let mut tomb = self.tombstones.lock().unwrap();
        tomb.insert(key, now.saturating_add(ttl_secs.clamp(1, MAX_BLIND_RUN_TTL_SECS)));
    }
}

fn derive_subkey(ikm: &[u8], salt: &[u8], info: &[u8]) -> Zeroizing<[u8; 32]> {
    let hk = Hkdf::<Sha256>::new(Some(salt), ikm);
    let mut out = Zeroizing::new([0u8; 32]);
    hk.expand(info, &mut *out).expect("hkdf expand 32 bytes");
    out
}

pub struct BlindRunCache {
    max_bytes: usize,
    used_bytes: usize,
    entries: HashMap<(RunKey, u64), SealedBlob>,
    order: VecDeque<(RunKey, u64)>,
}

impl BlindRunCache {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            used_bytes: 0,
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn has_entry(&mut self, run_key: RunKey, obj_id: u64) -> bool {
        self.prune_expired(now_secs());
        self.entries.contains_key(&(run_key, obj_id))
    }

    pub fn prune_expired(&mut self, now: u64) {
        let expired: Vec<(RunKey, u64)> = self
            .entries
            .iter()
            .filter(|(_, b)| now >= b.expires_at)
            .map(|(&k, _)| k)
            .collect();
        for k in expired {
            if let Some(old) = self.entries.remove(&k) {
                self.used_bytes = self.used_bytes.saturating_sub(old.plain_len);
            }
        }
        self.order.retain(|k| self.entries.contains_key(k));
    }

    pub fn seal(
        &mut self,
        run_key: RunKey,
        obj_id: u64,
        client_key: &[u8],
        plaintext: &[u8],
        ttl_secs: u64,
    ) -> bool {
        if client_key.is_empty() || plaintext.len() > self.max_bytes {
            return false;
        }
        let now = now_secs();
        self.prune_expired(now);
        let k = (run_key, obj_id);
        if let Some(old) = self.entries.remove(&k) {
            self.used_bytes = self.used_bytes.saturating_sub(old.plain_len);
            self.order.retain(|x| x != &k);
        }
        while self.used_bytes.saturating_add(plaintext.len()) > self.max_bytes {
            let Some(evict) = self.order.pop_front() else {
                break;
            };
            if let Some(old) = self.entries.remove(&evict) {
                self.used_bytes = self.used_bytes.saturating_sub(old.plain_len);
            }
        }
        let mut salt = [0u8; 16];
        let mut erase_secret = Zeroizing::new([0u8; 32]);
        if !fill_random(&mut salt) || !fill_random(&mut *erase_secret) {
            return false;
        }
        let _ = lock_and_hide_bytes(erase_secret.as_mut_ptr(), erase_secret.len());
        let client_sub = derive_subkey(client_key, &salt, CLIENT_SUBKEY_LABEL);
        let confirm = derive_subkey(&*client_sub, &salt, CONFIRM_LABEL);
        let mut ikm = Zeroizing::new([0u8; 64]);
        ikm[..32].copy_from_slice(&*client_sub);
        ikm[32..].copy_from_slice(&*erase_secret);
        let obj_key = derive_subkey(&*ikm, &salt, OBJECT_KEY_LABEL);
        let cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(&*obj_key));

        let mut chunks = Vec::with_capacity(plaintext.len().div_ceil(BLIND_CHUNK_BYTES));
        for (ci, slice) in plaintext.chunks(BLIND_CHUNK_BYTES).enumerate() {
            let mut nonce = [0u8; 12];
            if !fill_random(&mut nonce) {
                return false;
            }
            let aad = chunk_aad(run_key, obj_id, ci as u64);
            let mut buf = slice.to_vec();
            let Ok(tag) = cipher.encrypt_in_place_detached(Nonce::from_slice(&nonce), &aad, &mut buf) else {
                buf.zeroize();
                return false;
            };
            let mut tag_arr = [0u8; 16];
            tag_arr.copy_from_slice(tag.as_slice());
            chunks.push(SealedChunk {
                nonce,
                tag: tag_arr,
                ciphertext: buf,
            });
        }

        let ttl = ttl_secs.clamp(1, MAX_BLIND_RUN_TTL_SECS);
        let blob = SealedBlob {
            erase_secret,
            confirm_tag: *confirm,
            salt,
            plain_len: plaintext.len(),
            expires_at: now.saturating_add(ttl),
            chunks,
        };
        self.used_bytes += blob.plain_len;
        self.entries.insert(k, blob);
        self.order.push_back(k);
        true
    }

    pub fn open(&mut self, run_key: RunKey, obj_id: u64, client_key: &[u8]) -> Option<Vec<u8>> {
        let now = now_secs();
        self.prune_expired(now);
        let k = (run_key, obj_id);
        let blob = self.entries.get(&k)?;
        let client_sub = derive_subkey(client_key, &blob.salt, CLIENT_SUBKEY_LABEL);
        let confirm = derive_subkey(&*client_sub, &blob.salt, CONFIRM_LABEL);
        if confirm.ct_eq(&blob.confirm_tag).unwrap_u8() != 1 {
            return None;
        }
        let mut ikm = Zeroizing::new([0u8; 64]);
        ikm[..32].copy_from_slice(&*client_sub);
        ikm[32..].copy_from_slice(&*blob.erase_secret);
        let obj_key = derive_subkey(&*ikm, &blob.salt, OBJECT_KEY_LABEL);
        let cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(&*obj_key));

        let mut out = Vec::with_capacity(blob.plain_len);
        for (ci, ch) in blob.chunks.iter().enumerate() {
            let aad = chunk_aad(run_key, obj_id, ci as u64);
            let mut buf = ch.ciphertext.clone();
            if cipher
                .decrypt_in_place_detached(
                    Nonce::from_slice(&ch.nonce),
                    &aad,
                    &mut buf,
                    Tag::from_slice(&ch.tag),
                )
                .is_err()
            {
                buf.zeroize();
                return None;
            }
            out.extend_from_slice(&buf);
            buf.zeroize();
        }
        Some(out)
    }

    pub fn seal_kv_page(
        &mut self,
        run_key: RunKey,
        page_id: u64,
        client_key: &[u8],
        page: &BlindKvPage,
        ttl_secs: u64,
    ) -> bool {
        let Some(mut encoded) = page.encode() else {
            return false;
        };
        let ok = self.seal(run_key, page_id | KV_PAGE_OBJ_MASK, client_key, &encoded, ttl_secs);
        encoded.zeroize();
        ok
    }

    pub fn open_kv_page(
        &mut self,
        run_key: RunKey,
        page_id: u64,
        client_key: &[u8],
    ) -> Option<BlindKvPage> {
        let mut raw = self.open(run_key, page_id | KV_PAGE_OBJ_MASK, client_key)?;
        let decoded = BlindKvPage::decode(&raw);
        raw.zeroize();
        decoded
    }

    pub fn erase_run(&mut self, run_key: RunKey) -> usize {
        let keys: Vec<(RunKey, u64)> = self
            .entries
            .keys()
            .copied()
            .filter(|(rk, _)| *rk == run_key)
            .collect();
        let removed = keys.len();
        for k in keys {
            if let Some(old) = self.entries.remove(&k) {
                self.used_bytes = self.used_bytes.saturating_sub(old.plain_len);
            }
        }
        self.order.retain(|k| self.entries.contains_key(k));
        removed
    }
}

pub fn smart_resize_muse_vision(
    height: u32,
    width: u32,
    patch_size: u32,
    merge_size: u32,
    max_tokens: u32,
) -> (u32, u32) {
    let factor = (patch_size * merge_size).max(1);
    let mut ideal_h = height as f64 / factor as f64;
    let mut ideal_w = width as f64 / factor as f64;
    let ratio = if ideal_h > 0.0 { ideal_w / ideal_h } else { 1.0 };
    if ideal_h * ideal_w > max_tokens as f64 {
        ideal_h = (max_tokens as f64 / ratio).sqrt();
        ideal_w = ideal_h * ratio;
    }
    let hs = [ideal_h.floor() as u32, ideal_h.ceil() as u32];
    let ws = [ideal_w.floor() as u32, ideal_w.ceil() as u32];
    let target_ratio = width as f64 / height.max(1) as f64;
    let mut best: Option<(u32, u32, f64)> = None;
    for gh in hs {
        for gw in ws {
            if gh >= 1 && gw >= 1 && gh.saturating_mul(gw) <= max_tokens {
                let err = (gw as f64 / gh as f64 - target_ratio).abs();
                if best.is_none_or(|(_, _, be)| err < be) {
                    best = Some((gh, gw, err));
                }
            }
        }
    }
    let (ph, pw) = best
        .map(|(h, w, _)| (h, w))
        .unwrap_or_else(|| (ideal_h.round().max(1.0) as u32, ideal_w.round().max(1.0) as u32));
    (ph * factor, pw * factor)
}
