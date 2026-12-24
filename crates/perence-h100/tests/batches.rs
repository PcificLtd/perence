use anyhow::{Result, ensure};
use perence_a100::{
    cache::Row,
    device::{Device, Output, Prompt},
    weights::Format,
};
use qwen4_core::VOCAB_SIZE;

const CHECKPOINT: (&str, &str, Format) = ("H100_CHECKPOINT", "qwen.h8", Format::Fp8);

#[path = "../../perence-a100/src/device/batches.rs"]
mod batches;

#[test]
fn encrypted_restart_round_trip() -> Result<()> {
    use perence_a100::{policy::Prefixes, resume::Vault};
    use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
    use std::time::{Duration, Instant};
    use std::{fs, io::Write, path::PathBuf};
    struct Tmp(PathBuf);
    impl Drop for Tmp {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }
    let path = std::env::temp_dir().join(format!("perence-resume-{}", std::process::id()));
    fs::DirBuilder::new().mode(0o700).create(&path)?;
    let tmp = Tmp(path);
    let key = tmp.0.join("key");
    let mut f = fs::File::options()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&key)?;
    std::io::copy(
        &mut std::io::Read::take(fs::File::open("/dev/urandom")?, 32),
        &mut f,
    )?;
    f.flush()?;
    let format = Format::Fp8;
    let cache = format.cache(std::env::var("PERENCE_TEST_CACHE").ok().as_deref())?;
    let file = PathBuf::from(std::env::var(CHECKPOINT.0)?).join(CHECKPOINT.1);
    let mut dev = Device::open_for(&file, 5, 16384, 4096, true, true, (format, cache))?;
    let mut vault = Vault::for_device(&dev, &tmp.0, &key)?;
    let scope = "a".repeat(64);
    for n in [64usize, 320, 2048, 2240] {
        let ids = (0..n + 2)
            .map(|i| ((i * 1721 + 419) % 198871) as i32)
            .collect::<Vec<_>>();
        let rows = (0..n)
            .map(|i| Row::from_history(0, &ids, i))
            .collect::<Result<Vec<_>>>()?;
        dev.prefill(&rows, Output::Logits, true, true, &|_| false)?;
        let last = dev.logits.clone();
        dev.fork(0, 1)?;
        let mut prefixes = Prefixes::new(1, 1);
        prefixes.insert(
            1,
            &scope,
            None,
            &ids[..n],
            Some(Instant::now() + Duration::from_secs(30)),
        );
        assert_eq!(vault.store(&prefixes, &mut dev)?, 1);
        dev.clear(1)?;
        let mut restored = Prefixes::new(3, 1);
        assert_eq!(vault.load(&mut restored, &mut dev)?, 1);
        assert_eq!(
            restored.probe(&scope, None, &ids, Instant::now()).hit,
            Some((3, n))
        );
        dev.replay(Row::from_history(3, &ids, n - 1)?, Output::Logits)?;
        assert!(dev.logits == last);
        let mut draft = Vec::new();
        let mut scores = Vec::new();
        for slot in [0, 3] {
            let row = Row::from_history(slot, &ids, n)?;
            dev.propose(&[row], 7, false, None)?;
            draft.push(dev.proposals.tokens.clone());
            dev.step(&[row], 1, Output::Logits, true)?;
            scores.push(dev.logits.clone());
        }
        assert_eq!(draft[0], draft[1]);
        assert!(scores[0].iter().all(|x| x.is_finite()));
        assert!(scores[0] == scores[1]);
        dev.clear(0)?;
        dev.clear(3)?;
    }
    Ok(())
}
