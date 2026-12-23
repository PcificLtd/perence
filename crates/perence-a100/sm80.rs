pub fn verify(code: &str, assembler: &str) -> Result<(), String> {
    let mut spill_report = false;
    for line in assembler.lines() {
        for item in line.split(',') {
            if item.contains("bytes spill") {
                if !item.trim_start().starts_with("0 bytes spill ") {
                    return Err(format!("register spill in {line}"));
                }
                spill_report = true;
            }
        }
    }
    if !spill_report {
        return Err("missing ptxas spill report".into());
    }
    let mut native = false;
    let required = [
        "IMMA.16832.S8.S8",
        "IDP.4A.S8.S8",
        "HMMA.16816.F32.BF16",
        "LDGSTS",
    ];
    let mut found = [false; 4];
    for line in code.lines() {
        let s = line.trim_start();
        if let Some(arch) = s.strip_prefix("arch = ") {
            if arch.trim() != "sm_80" {
                return Err(format!("unexpected CUDA architecture {arch}"));
            }
            native = true;
        }
        let Some((_, insn)) = s.split_once("*/") else {
            continue;
        };
        let Some(op) = insn.split_ascii_whitespace().find(|t| !t.starts_with('@')) else {
            continue;
        };
        if matches!(op.split('.').next(), Some("LDL" | "STL")) {
            return Err(format!("local memory operation in {s}"));
        }
        for (i, name) in required.iter().enumerate() {
            if op.starts_with(name) {
                found[i] = true;
            }
        }
    }
    if !native {
        return Err("missing sm_80 device code".into());
    }
    for (name, seen) in required.into_iter().zip(found) {
        if !seen {
            return Err(format!("missing {name}"));
        }
    }
    Ok(())
}
