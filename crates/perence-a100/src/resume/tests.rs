use super::*;
use std::os::unix::fs::{PermissionsExt, symlink};
use std::sync::atomic::{AtomicU64, Ordering};

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static ID: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "perence-test-{}-{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        fs::set_permissions(&root, fs::Permissions::from_mode(0o700)).unwrap();
        let key = root.join("key");
        fs::write(&key, [0x51u8; 32]).unwrap();
        fs::set_permissions(key, fs::Permissions::from_mode(0o600)).unwrap();
        Self(root)
    }

    fn open(&self) -> Result<Vault> {
        Vault::open(
            &self.0,
            &self.0.join("key"),
            [0xab; 32],
            KvCacheDType::FP8E4M3,
            true,
        )
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn interrupted_seal_keeps_committed_prefix_without_blocking_next_save() {
    let tmp = Temp::new();
    let pending = tmp.0.join("perence.resume.new");
    let vault = tmp.open().unwrap();
    vault.seal(Zeroizing::new(vec![7; 32])).unwrap();
    fs::write(&pending, [0x41; 12]).unwrap();
    fs::set_permissions(&pending, fs::Permissions::from_mode(0o600)).unwrap();
    assert!(tmp.open().is_err());
    assert!(pending.exists());
    drop(vault);
    let mut vault = tmp.open().unwrap();
    assert!(!pending.exists());
    assert_eq!(&**vault.take().unwrap().unwrap(), &[7; 32]);
    vault.seal(Zeroizing::new(vec![8; 32])).unwrap();
    drop(vault);
    assert_eq!(&**tmp.open().unwrap().take().unwrap().unwrap(), &[8; 32]);
}

#[test]
fn reserved_storage_cannot_consume_a_key_or_follow_a_link() {
    let tmp = Temp::new();
    let key = tmp.0.join("key");
    let pending = tmp.0.join("perence.resume.new");
    symlink(&key, &pending).unwrap();
    assert!(tmp.open().is_err());
    assert!(pending.is_symlink());
    fs::remove_file(&pending).unwrap();
    for path in [pending, tmp.0.join(FILE)] {
        fs::rename(&key, &path).unwrap();
        assert!(Vault::open(&tmp.0, &path, [0xab; 32], KvCacheDType::FP8E4M3, true).is_err());
        assert_eq!(fs::read(&path).unwrap(), [0x51; 32]);
        fs::rename(path, &key).unwrap();
    }
}

#[test]
fn private_locked_consumed_once() {
    let tmp = Temp::new();
    let mut vault = tmp.open().unwrap();
    assert!(tmp.open().is_err());
    assert!(vault.take().unwrap().is_none());
    let payload = b"prefix snapshot data";
    vault.seal(Zeroizing::new(payload.to_vec())).unwrap();
    let encrypted = fs::read(tmp.0.join(FILE)).unwrap();
    assert!(!encrypted.windows(payload.len()).any(|v| v == payload));
    drop(vault);
    let mut vault = tmp.open().unwrap();
    assert_eq!(&**vault.take().unwrap().unwrap(), payload);
    assert!(vault.take().unwrap().is_none());
    vault.seal(Zeroizing::new(payload.to_vec())).unwrap();
    assert_ne!(fs::read(tmp.0.join(FILE)).unwrap(), encrypted);
}

#[test]
fn rejects_tampering_wrong_model_draft_or_precision() {
    let tmp = Temp::new();
    let path = tmp.0.join(FILE);
    let mut vault = tmp.open().unwrap();
    vault.seal(Zeroizing::new(vec![9; 32])).unwrap();
    let original = fs::read(&path).unwrap();
    for i in [0, 12, original.len() - 1] {
        let mut changed = original.clone();
        changed[i] ^= 1;
        fs::write(&path, changed).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
        assert!(vault.take().is_err());
    }
    drop(vault);
    for (digest, kv, draft) in [
        ([1; 32], KvCacheDType::FP8E4M3, true),
        ([0xab; 32], KvCacheDType::BF16, true),
        ([0xab; 32], KvCacheDType::FP8E4M3, false),
    ] {
        tmp.open()
            .unwrap()
            .seal(Zeroizing::new(vec![3; 32]))
            .unwrap();
        let mut other = Vault::open(&tmp.0, &tmp.0.join("key"), digest, kv, draft).unwrap();
        assert!(other.take().is_err());
    }
}

#[test]
fn refuses_public_directories_weak_permissions_and_links() {
    let tmp = Temp::new();
    let key = tmp.0.join("key");
    fs::set_permissions(&tmp.0, fs::Permissions::from_mode(0o750)).unwrap();
    assert!(tmp.open().is_err());
    fs::set_permissions(&tmp.0, fs::Permissions::from_mode(0o700)).unwrap();
    fs::set_permissions(&key, fs::Permissions::from_mode(0o640)).unwrap();
    assert!(tmp.open().is_err());
    fs::set_permissions(&key, fs::Permissions::from_mode(0o600)).unwrap();
    fs::rename(&key, tmp.0.join("real")).unwrap();
    symlink(tmp.0.join("real"), &key).unwrap();
    assert!(tmp.open().is_err());
}

#[test]
fn only_active_text_snapshots_on_whole_index_tiles() {
    let now = Instant::now();
    let exp = Some(now + Duration::from_secs(30));
    let mut p = Prefixes::new(5, 7);
    let key = "a".repeat(64);
    p.insert(5, &key, None, &[5; 64], exp);
    p.insert(6, &key, None, &[5; 65], exp);
    p.insert(7, &key, None, &[5; 128], Some(now));
    p.insert(8, &key, Some([4; 32]), &[5; 128], exp);
    p.insert(9, &key, None, &[5; 128], None);
    p.insert(10, &key, None, &[6; 128], exp);
    p.insert(11, &key, None, &[], exp);
    let slots = p
        .resumable(now)
        .into_iter()
        .map(|r| r.slot)
        .collect::<Vec<_>>();
    assert_eq!(slots, [10, 5]);
    assert!(p.resumable(now + Duration::from_secs(30)).is_empty());
    p.delete(&key);
    assert!(p.resumable(now).is_empty());
}

struct Mock {
    room: usize,
    progress: Vec<(usize, usize, u8)>,
}

impl State for Mock {
    fn bytes(&self, len: usize) -> usize {
        len * 2
    }
    fn available(&self) -> usize {
        self.room
    }
    fn transfer(&mut self, slot: usize, len: usize, body: &mut [u8], restore: bool) -> Result<()> {
        assert_eq!(body.len(), self.bytes(len));
        if restore {
            self.room -= len.next_multiple_of(256);
            assert!(body.iter().all(|&x| x == body[0]));
            self.progress.push((slot, len, body[0]));
        } else {
            body.fill(slot as u8);
        }
        Ok(())
    }
}

#[test]
fn preserves_recent_prefixes_exactly_and_never_extends_ttl() {
    let tmp = Temp::new();
    let mut vault = tmp.open().unwrap();
    let mut cache = Prefixes::new(6, 4);
    let mut dev = Mock {
        room: 512,
        progress: vec![],
    };
    let now = Instant::now();
    let stop = now + Duration::from_secs(60);
    let a = "e".repeat(64);
    let b = "b".repeat(64);
    cache.insert(6, &a, None, &[1; 64], Some(stop));
    cache.insert(7, &b, None, &[7; 256], Some(stop));
    cache.insert(8, &a, None, &[1; 128], Some(stop));
    assert_eq!(vault.save(&cache, &mut dev).unwrap(), 2);
    let mut live = Prefixes::new(2, 3);
    assert_eq!(vault.restore(&mut live, &mut dev, 512).unwrap(), 2);
    assert_eq!(dev.progress, [(2, 128, 8), (3, 256, 7)]);
    assert_eq!(live.probe(&a, None, &[1; 129], now).hit, Some((2, 128)));
    assert_eq!(live.probe(&a, None, &[7; 256], now).hit, None);
    assert_eq!(live.probe(&b, None, &[7; 256], stop).hit, None);
    assert!(live.resumable(now).iter().all(|x| x.expires <= stop));
    assert_eq!(vault.restore(&mut live, &mut dev, 512).unwrap(), 0);
    assert_eq!(vault.save(&live, &mut dev).unwrap(), 2);
    let mut too_small = Prefixes::new(0, 1);
    assert_eq!(vault.restore(&mut too_small, &mut dev, 256).unwrap(), 0);
}

#[test]
fn skips_expired_entries_and_validates_token_count_before_transfers() {
    let tmp = Temp::new();
    let mut vault = tmp.open().unwrap();
    let mut live = Prefixes::new(1, 2);
    let mut dev = Mock {
        room: 8192,
        progress: vec![],
    };
    for malformed in [vec![0xff; 76], vec![1; 7], vec![0x31; 600]] {
        vault.seal(Zeroizing::new(malformed)).unwrap();
        assert!(vault.restore(&mut live, &mut dev, 8192).is_err());
        assert!(dev.progress.is_empty());
    }
    live.insert(
        1,
        &"a".repeat(64),
        None,
        &[1; 64],
        Some(Instant::now() - Duration::from_secs(2)),
    );
    assert_eq!(vault.save(&live, &mut dev).unwrap(), 0);
    assert!(vault.take().unwrap().is_none());
}

#[test]
fn speculative_read_never_consumes_before_the_device_is_ready() {
    let tmp = Temp::new();
    tmp.open()
        .unwrap()
        .seal(Zeroizing::new(vec![25; 48]))
        .unwrap();
    let path = tmp.0.join(FILE);
    {
        let mut v = tmp.open().unwrap();
        v.stage().unwrap();
        assert!(path.is_file());
    }
    let mut v = tmp.open().unwrap();
    v.stage().unwrap();
    assert_eq!(&*v.take().unwrap().unwrap(), &[25u8; 48]);
    assert!(!path.exists());
    assert!(v.take().unwrap().is_none());
}
