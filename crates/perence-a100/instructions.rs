pub fn verify_instructions<const N: usize>(
    code: &str,
    assembler: &str,
    arch_name: &str,
    required: [&str; N],
) -> Result<(), String> {
    let mut loads = false;
    let mut stores = false;
    for line in assembler.lines() {
        for item in line.split(',') {
            if item.contains("bytes spill") {
                if !item.trim_start().starts_with("0 bytes spill ") {
                    return Err(format!("register spill in {line}"));
                }
                loads |= item.contains("spill loads");
                stores |= item.contains("spill stores");
            }
        }
    }
    if !loads || !stores {
        return Err("missing ptxas spill report".into());
    }
    let mut native = false;
    let mut found = [false; N];
    for line in code.lines() {
        let s = line.trim_start();
        if let Some(arch) = s.strip_prefix("arch = ") {
            if arch.trim() != arch_name {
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
        return Err(format!("missing {arch_name} device code"));
    }
    for (name, seen) in required.into_iter().zip(found) {
        if !seen {
            return Err(format!("missing {name}"));
        }
    }
    Ok(())
}
