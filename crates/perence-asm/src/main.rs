mod cubin;
mod schedule;
mod sm121;
mod tune;

use std::{env, fs, process::ExitCode};

fn assemble(source: &str) -> Result<Vec<u8>, String> {
    let mut name = None;
    let mut code = Vec::new();
    let mut registers = 0;
    let mut exited = false;
    for (i, raw) in source.lines().enumerate() {
        let line = raw.split("//").next().unwrap().trim();
        if line.is_empty() {
            continue;
        }
        let error = |msg: &str| format!("line {}: {msg}: {line}", i + 1);
        if name.is_none() {
            let Some(symbol) = line.strip_prefix(".kernel ").map(str::trim) else {
                return Err(error("expected .kernel NAME"));
            };
            if symbol.is_empty()
                || !symbol
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_')
            {
                return Err(error("invalid kernel name"));
            }
            name = Some(symbol);
            continue;
        }
        if exited {
            return Err(error("unexpected instruction after EXIT"));
        }
        let (word, exit) = sm121::encode(line, &mut registers).map_err(error)?;
        code.extend(word.to_le_bytes());
        exited = exit;
    }
    if !exited {
        return Err(format!(
            "line {}: expected a final EXIT",
            source.lines().count() + 1
        ));
    }
    let exit_offset = code.len() - 16;
    code.extend(sm121::TRAP_LOOP.to_le_bytes());
    let size = (code.len() + 128).next_multiple_of(128);
    while code.len() < size {
        code.extend(sm121::PAD.to_le_bytes());
    }
    Ok(cubin::emit(
        name.unwrap(),
        code,
        registers.max(8),
        exit_offset as u32,
    ))
}

fn run() -> Result<(), String> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if args.first().is_some_and(|s| s == "tune") {
        return tune::run(&args[1..]);
    }
    let [input, output] = args.as_slice() else {
        return Err("usage: perence-asm INPUT.sass OUTPUT.cubin".into());
    };
    let source = fs::read_to_string(input).map_err(|e| format!("{input:?}: {e}"))?;
    let image = assemble(&source)?;
    fs::write(output, image).map_err(|e| format!("{output:?}: {e}"))
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("perence-asm: {e}");
            ExitCode::FAILURE
        }
    }
}
