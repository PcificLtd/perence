use std::path::Path;
use std::time::Instant;

use anyhow::{Result, bail};
use perence_a100::weights::{Image, pack};

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let start = Instant::now();
    match args.as_slice() {
        [flag, base, draft, path] if flag == "--audit" => {
            let report = Image::open(Path::new(path))?.audit(Path::new(base), Path::new(draft))?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        [flag, path] if flag == "--verify" => Image::open(Path::new(path))?.verify()?,
        [base, draft, out] => pack(Path::new(base), Path::new(draft), Path::new(out))?,
        _ => bail!(
            "usage: a100-pack <model-dir> <dflash-dir> <output> | --verify <image> | --audit <model-dir> <dflash-dir> <image>"
        ),
    }
    eprintln!("completed in {:.3}s", start.elapsed().as_secs_f64());
    Ok(())
}
