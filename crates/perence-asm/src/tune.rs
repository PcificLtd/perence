use crate::schedule::variants;
use std::{ffi::OsString, fs, path::Path, process::Command};

type Ratios = [f64; 4];
fn ratios(log: &str) -> Result<Ratios, String> {
    let mut rows = log
        .lines()
        .filter(|s| s.starts_with("n=") || s.contains(" median "));
    let mut times = [0.; 4];
    let bad = || "incomplete document_up runner output".to_string();
    for n in [1, 41, 256, 257, 1024, 2048, 4096] {
        let line = rows.next().ok_or_else(bad)?;
        if !line.starts_with(&format!("n={n} "))
            || !line.ends_with("packed output, padding and scales identical")
        {
            return Err(bad());
        }
        if matches!(n, 1 | 41 | 257) {
            continue;
        }
        let mut time = |prefix: &str| {
            rows.next()
                .and_then(|line| line.strip_prefix(prefix))
                .and_then(|s| s.split_once(" ms"))
                .and_then(|(v, _)| v.parse::<f64>().ok())
                .filter(|v| v.is_finite() && *v > 0.)
                .ok_or_else(bad)
        };
        let a = time("CUDA median ")?;
        let b = time("PTX median ")?;
        times[match n {
            256 => 0,
            1024 => 1,
            2048 => 2,
            _ => 3,
        }] = b / a;
    }
    if rows.next().is_some() {
        return Err(bad());
    }
    Ok(times)
}
fn median(runs: &[Ratios; 3], i: usize) -> f64 {
    let mut values = runs.map(|r| r[i]);
    values.sort_by(f64::total_cmp);
    values[1]
}
fn confirmed(runs: [Ratios; 3]) -> bool {
    median(&runs, 3) < 0.99 && (0..3).all(|i| median(&runs, i) <= 1.03)
}

fn disassemble(path: &Path) -> Result<Vec<u8>, String> {
    let dump = Command::new("cuobjdump")
        .arg("-sass")
        .arg(path)
        .output()
        .map_err(|e| e.to_string())?;
    let sass = String::from_utf8_lossy(&dump.stdout);
    let expected = if sass.contains("@P1 OMMA.SF.") {
        24
    } else {
        16
    };
    if !dump.status.success()
        || !dump.stderr.is_empty()
        || sass.matches("OMMA.SF.").count() != expected
    {
        return Err(format!(
            "invalid SASS in {}: {}",
            path.display(),
            String::from_utf8_lossy(&dump.stderr)
        ));
    }
    Ok(dump.stdout)
}

pub fn run(args: &[OsString]) -> Result<(), String> {
    let [ptx, cuda, runner, out] = args else {
        return Err("usage: perence-asm tune DOCUMENT_UP.ptx CUDA.cubin RUNNER OUT".into());
    };
    let dir = Path::new(out);
    let io = |e: std::io::Error| e.to_string();
    fs::create_dir(dir).map_err(io)?;
    let base = dir.join("ptxas.cubin");
    if !Command::new("ptxas")
        .args(["-v", "-O3", "-arch=sm_121a"])
        .arg(ptx)
        .arg("-o")
        .arg(&base)
        .status()
        .map_err(io)?
        .success()
    {
        return Err("ptxas failed".into());
    }
    let schedules = variants(&fs::read(&base).map_err(io)?)?;
    let measure = |label: &str, a: &Path, b: &Path, confirm: bool| -> Result<Ratios, String> {
        let mut command = Command::new(runner);
        command.arg(a).arg(b);
        if confirm {
            command.arg("--confirm");
        }
        let result = command.output().map_err(io)?;
        let mut log = format!("reference={} candidate={}\n", a.display(), b.display());
        log.push_str(&String::from_utf8_lossy(&result.stdout));
        log.push_str(&String::from_utf8_lossy(&result.stderr));
        fs::write(dir.join(format!("{label}.log")), &log).map_err(io)?;
        if !result.status.success() {
            return Err(format!("{label} failed ({})", result.status));
        }
        let times = ratios(&log)?;
        if !confirm {
            println!("{label} relative times {times:.4?}");
        }
        Ok(times)
    };
    measure("oracle", Path::new(cuda), &base, false)?;
    let mut ranked = Vec::new();
    for (name, bytes) in schedules {
        let path = dir.join(format!("{name}.cubin"));
        fs::write(&path, bytes).map_err(io)?;
        match disassemble(&path).and_then(|_| measure(&name, &base, &path, false)) {
            Ok(r) => ranked.push((r[3], name, path)),
            Err(e) => eprintln!("rejected {e}"),
        }
    }
    if ranked.is_empty() {
        return Err("no valid schedules".into());
    }
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut winner = (1.0, String::from("ptxas"), base.clone());
    'finalists: for (_, name, path) in ranked.into_iter().take(3) {
        let mut runs = [[0.; 4]; 3];
        for (i, r) in runs.iter_mut().enumerate() {
            let label = format!("confirm-{i}-{name}");
            let result = if i == 1 {
                measure(&label, &path, &base, true).map(|row| row.map(|v| 1. / v))
            } else {
                measure(&label, &base, &path, true)
            };
            match result {
                Ok(row) => {
                    println!("{label} relative times {row:.4?}");
                    *r = row;
                }
                Err(e) => {
                    eprintln!("rejected {e}");
                    continue 'finalists;
                }
            }
        }
        let ratio = median(&runs, 3);
        if confirmed(runs) && ratio < winner.0 {
            winner = (ratio, name, path);
        }
    }
    let (ratio, name, path) = winner;
    measure("final-cuda", Path::new(cuda), &path, false)?;
    fs::write(dir.join("winner.sass"), disassemble(&path)?).map_err(io)?;
    fs::copy(path, dir.join("winner.cubin")).map_err(io)?;
    println!(
        "winner {name} 4096 time reduction vs ptxas {:.2}%",
        (1. - ratio) * 100.
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn require_repeatable_gain_and_protect_smaller_tiles() {
        let good = [1.0, 1.01, 0.98, 0.94];
        assert!(confirmed([good, good, [1.0, 1.0, 1.0, 1.01]]));
        assert!(!confirmed([good, [1.0; 4], [1.0; 4]]));
        assert!(!confirmed([[1.15, 1.0, 0.98, 0.9]; 3]));
        assert!(!confirmed([[1.0, 1.0, 1.0, 0.998]; 3]));
    }
    #[test]
    fn refuses_unrecognized_code() {
        assert!(variants(&vec![0; 20616]).is_err());
        assert!(variants(b"").is_err());
    }
    #[test]
    fn incomplete_run_cannot_win() {
        assert!(ratios("CUDA median 7.00 ms\nPTX median 1.0 ms").is_err());
    }

    #[test]
    fn reads_all_seven_checks_and_four_timed_sizes() {
        let mut log = String::new();
        for n in [1, 41, 256, 257, 1024, 2048, 4096] {
            log.push_str(&format!(
                "n={n} groups=22 packed output, padding and scales identical\n"
            ));
            if matches!(n, 256 | 1024 | 2048 | 4096) {
                log.push_str("CUDA median 4 ms []\nPTX median 3 ms []\n");
            }
        }
        assert_eq!(ratios(&log).unwrap(), [0.75; 4]);
        assert!(ratios(&log.replace("n=257 ", "n=256 ")).is_err());
        assert!(ratios(&log.replace("3 ms", "NaN ms")).is_err());
        assert!(ratios(&log.replace("4 ms", "0 ms")).is_err());
    }
}
