#[cfg(test)]
mod tests;

use std::{
    fs::{self, File},
    io::{Read, Write},
    os::unix::fs::{MetadataExt, OpenOptionsExt},
    path::{Path, PathBuf},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use crate::policy::Prefixes;
use aes_gcm::{Aes256Gcm, KeyInit, Nonce, Tag, aead::AeadInPlace};
use anyhow::{Context, Result, ensure};
use qwen4_core::KvCacheDType;
use zeroize::Zeroizing;

const FILE: &str = "perence.resume";
const STAGING: &str = "perence.resume.new";
const BUDGET: usize = 512 << 20;

pub struct Vault {
    _lock: File,
    root: PathBuf,
    key: Zeroizing<[u8; 32]>,
    binding: [u8; 36],
    staged: Option<Zeroizing<Vec<u8>>>,
}

fn private(path: &Path, dir: bool) -> Result<File> {
    let file = File::options()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)?;
    let meta = file.metadata()?;
    ensure!(
        meta.uid() == unsafe { libc::geteuid() }
            && meta.mode() & 0o077 == 0
            && if dir {
                meta.is_dir()
            } else {
                meta.is_file() && meta.nlink() == 1
            },
        "expected private session storage"
    );
    Ok(file)
}

impl Vault {
    pub(crate) fn open(
        root: &Path,
        key_path: &Path,
        image: [u8; 32],
        cache: KvCacheDType,
        draft: bool,
    ) -> Result<Self> {
        let lock = private(root, true)?;
        lock.try_lock().context("session directory in use")?;
        let mut source = private(key_path, false)?;
        let key_meta = source.metadata()?;
        ensure!(key_meta.len() == 32, "expected a 32-byte session key");
        let mut key = Zeroizing::new([0u8; 32]);
        source.read_exact(&mut *key)?;
        for name in [FILE, STAGING] {
            let path = root.join(name);
            match fs::symlink_metadata(&path) {
                Ok(_) => {
                    let meta = private(&path, false)?.metadata()?;
                    ensure!(
                        (meta.dev(), meta.ino()) != (key_meta.dev(), key_meta.ino()),
                        "key uses a session filename"
                    );
                    if name == STAGING {
                        fs::remove_file(path)?;
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e.into()),
            }
        }
        let mut binding = [0u8; 36];
        binding[..32].copy_from_slice(&image);
        binding[32..].copy_from_slice(&[1, 0, cache.bytes_per_element() as u8, u8::from(draft)]);
        Ok(Self {
            _lock: lock,
            root: root.to_owned(),
            key,
            binding,
            staged: None,
        })
    }

    fn seal(&self, mut data: Zeroizing<Vec<u8>>) -> Result<()> {
        ensure!((1..=BUDGET).contains(&data.len()), "invalid session length");
        let mut nonce = [0; 12];
        getrandom::getrandom(&mut nonce).map_err(|_| anyhow::anyhow!("no system randomness"))?;
        let tag = Aes256Gcm::new((&*self.key).into())
            .encrypt_in_place_detached(&Nonce::from(nonce), &self.binding, &mut data)
            .map_err(|_| anyhow::anyhow!("cannot seal session"))?;
        let staging = self.root.join(STAGING);
        let mut f = File::options()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&staging)?;
        let result = (|| -> Result<()> {
            f.write_all(&nonce)?;
            f.write_all(&tag)?;
            f.write_all(&data)?;
            f.sync_all()?;
            fs::rename(&staging, self.root.join(FILE))?;
            Ok(())
        })();
        if result.is_err() {
            let _ = fs::remove_file(staging);
        }
        result
    }

    pub(crate) fn stage(&mut self) -> Result<()> {
        self.staged = self.read()?;
        Ok(())
    }

    fn take(&mut self) -> Result<Option<Zeroizing<Vec<u8>>>> {
        let result = match self.staged.take() {
            Some(data) => Some(data),
            None => self.read()?,
        };
        if result.is_some() {
            fs::remove_file(self.root.join(FILE))?;
        }
        Ok(result)
    }

    fn read(&self) -> Result<Option<Zeroizing<Vec<u8>>>> {
        let path = self.root.join(FILE);
        if !path.try_exists()? {
            return Ok(None);
        }
        let mut f = private(&path, false)?;
        let size = usize::try_from(f.metadata()?.len())?;
        ensure!(
            (29..=BUDGET + 28).contains(&size),
            "invalid session file size"
        );
        let mut nonce = [0; 12];
        let mut tag = [0; 16];
        f.read_exact(&mut nonce)?;
        f.read_exact(&mut tag)?;
        let mut data = Zeroizing::new(vec![0; size - 28]);
        f.read_exact(&mut data)?;
        Aes256Gcm::new((&*self.key).into())
            .decrypt_in_place_detached(
                &Nonce::from(nonce),
                &self.binding,
                &mut data,
                &Tag::from(tag),
            )
            .map_err(|_| anyhow::anyhow!("session authentication failed"))?;
        Ok(Some(data))
    }
}

pub(crate) trait State {
    fn bytes(&self, len: usize) -> usize;
    fn available(&self) -> usize;
    fn transfer(&mut self, slot: usize, len: usize, body: &mut [u8], restore: bool) -> Result<()>;
}

const HEADER: usize = 84;
const LIFE: Duration = Duration::from_secs(600);

fn epoch() -> Result<u64> {
    Ok(SystemTime::now()
        .duration_since(UNIX_EPOCH)?
        .as_millis()
        .try_into()?)
}

impl Vault {
    fn save(&self, cache: &Prefixes, dev: &mut impl State) -> Result<usize> {
        let stamp = epoch()?;
        let now = Instant::now();
        let mut chosen = Vec::new();
        let mut size = 0;
        for r in cache.resumable(now) {
            if chosen
                .iter()
                .any(|(q, _): &(crate::policy::Retained<'_>, usize)| q.scope == r.scope)
            {
                continue;
            }
            let len = r.ids.len();
            let part = dev.bytes(len);
            let bytes = HEADER + len * 4 + part;
            if bytes > BUDGET - size {
                continue;
            }
            ensure!(
                r.scope.len() == 64 && r.scope.bytes().all(|b| b.is_ascii_hexdigit()),
                "invalid prefix identity"
            );
            size += bytes;
            chosen.push((r, part));
        }
        let count = chosen.len();
        if count > 0 {
            let mut data = Zeroizing::new(Vec::with_capacity(size));
            for (r, part) in chosen {
                let life = (r.expires - now).min(LIFE);
                let deadline = stamp + life.as_millis() as u64;
                data.extend_from_slice(&stamp.to_le_bytes());
                data.extend_from_slice(&deadline.to_le_bytes());
                data.extend_from_slice(&(r.ids.len() as u32).to_le_bytes());
                data.extend_from_slice(r.scope.as_bytes());
                data.extend_from_slice(bytemuck::cast_slice(r.ids));
                let offset = data.len();
                data.resize(offset + part, 0);
                dev.transfer(r.slot, r.ids.len(), &mut data[offset..], false)?;
            }
            self.seal(data)?;
        }
        Ok(count)
    }

    fn restore(
        &mut self,
        cache: &mut Prefixes,
        dev: &mut impl State,
        capacity: usize,
    ) -> Result<usize> {
        let Some(mut data) = self.take()? else {
            return Ok(0);
        };
        let now = Instant::now();
        let stamp = epoch()?;
        let mut tail = &mut data[..];
        let mut count = 0;
        while !tail.is_empty() {
            let (h, rest) = tail
                .split_at_mut_checked(HEADER)
                .context("short session metadata")?;
            let start = u64::from_le_bytes(h[..8].try_into()?);
            let end = u64::from_le_bytes(h[8..16].try_into()?);
            let n = u32::from_le_bytes(h[16..20].try_into()?) as usize;
            let scope = std::str::from_utf8(&h[20..])?;
            ensure!(
                (64..=crate::cache::LIMIT).contains(&n)
                    && n.is_multiple_of(64)
                    && scope.bytes().all(|b| b.is_ascii_hexdigit())
                    && end >= start
                    && end - start <= LIFE.as_millis() as u64,
                "invalid session metadata"
            );
            let (ids, rest) = rest
                .split_at_mut_checked(n * 4)
                .context("short session tokens")?;
            let (body, rest) = rest
                .split_at_mut_checked(dev.bytes(n))
                .context("short session state")?;
            tail = rest;
            if stamp < start
                || stamp + 1 >= end
                || n > capacity
                || n.next_multiple_of(crate::cache::PAGE) > dev.available()
            {
                continue;
            }
            let Some(slot) = cache.slot() else { break };
            let expires = now + Duration::from_millis(end - stamp - 1);
            let ids: &[i32] = bytemuck::try_cast_slice(ids)
                .map_err(|_| anyhow::anyhow!("misaligned session tokens"))?;
            ensure!(
                ids.iter().all(|&x| (x as usize) < qwen4_core::VOCAB_SIZE),
                "invalid token"
            );
            dev.transfer(slot, n, body, true)?;
            cache.insert(slot, scope, None, ids, Some(expires));
            count += 1;
        }
        Ok(count)
    }
}

#[cfg(feature = "native")]
use crate::device::Device;

#[cfg(feature = "native")]
impl Vault {
    pub fn for_device(dev: &Device, dir: &Path, key: &Path) -> Result<Self> {
        let (image, cache, draft) = dev.session_format();
        Self::open(dir, key, image, cache, draft)
    }
    fn check(&self, dev: &Device) -> Result<()> {
        let (image, cache, draft) = dev.session_format();
        ensure!(
            self.binding[..32] == image
                && self.binding[34] == cache.bytes_per_element() as u8
                && self.binding[35] == u8::from(draft),
            "wrong session model"
        );
        Ok(())
    }
    pub fn load(&mut self, cache: &mut Prefixes, dev: &mut Device) -> Result<usize> {
        self.check(dev)?;
        self.restore(cache, dev, dev.capacity)
    }
    pub fn store(&self, cache: &Prefixes, dev: &mut Device) -> Result<usize> {
        self.check(dev)?;
        self.save(cache, dev)
    }
}
