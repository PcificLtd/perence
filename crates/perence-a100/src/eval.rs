use crate::cache::Row;
use crate::device::{Device, Output};
use anyhow::{Context, Result, ensure};
use qwen4_server::qwen4_tokenizer::Qwen4Tokenizer;
use serde::Deserialize;
use serde_json::json;
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::time::Instant;

#[derive(Deserialize)]
struct Request {
    text: Option<String>,
    ids: Option<Vec<i32>>,
    tokens: usize,
    chunk: Option<usize>,
    logits: Option<String>,
    fork: Option<usize>,
    steps: Option<usize>,
    shortlist: Option<bool>,
}

fn run(req: Request, dev: &mut Device, tok: &Qwen4Tokenizer) -> Result<serde_json::Value> {
    let mut ids = req
        .ids
        .unwrap_or_else(|| tok.tokenize_segment(req.text.as_deref().unwrap_or(""), true));
    let n = ids.len();
    let size = req.chunk.unwrap_or(dev.chunk);
    ensure!(
        n > 0 && size > 0 && size <= dev.chunk && req.tokens > 0,
        "invalid request"
    );
    let t0 = Instant::now();
    let mut slot = 0;
    let split = req.fork.unwrap_or(n);
    ensure!(split > 0 && split <= n, "invalid fork point");
    let mut start = 0;
    while start < n {
        let end = (start + size).min(if start < split { split } else { n });
        let rows = (start..end)
            .map(|i| Row::from_history(slot, &ids, i))
            .collect::<Result<Vec<_>>>()?;
        let output = if end < n {
            Output::None
        } else if req.logits.is_some() {
            Output::Logits
        } else {
            Output::Greedy
        };
        dev.step(&rows, end - start, output, false)?;
        if end == split && split < n {
            dev.fork(0, 1)?;
            dev.clear(0)?;
            slot = 1;
        }
        start = end;
    }
    let picked = if let Some(path) = &req.logits {
        ensure!(
            dev.logits.iter().all(|f| f.is_finite()),
            "non-finite logits"
        );
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)?
            .write_all(bytemuck::cast_slice(&dev.logits))?;
        dev.logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as i32
    } else {
        dev.picks[0]
    };
    let prefill = t0.elapsed().as_secs_f64();
    let decode = Instant::now();
    let steps = req.steps.unwrap_or_default();
    ensure!(steps <= 7, "invalid DFlash2 depth");
    let mut accepted = 0;
    let mut drafted = 0;
    ids.push(picked);
    while ids.len() - n < req.tokens && ![248044, 248046].contains(ids.last().unwrap()) {
        let start = ids.len() - 1;
        let row = Row::from_history(slot, &ids, start)?;
        let count = steps.min(req.tokens - (ids.len() - n) - 1);
        if count == 0 {
            dev.step(&[row], 1, Output::Greedy, false)?;
            ids.push(dev.picks[0]);
            continue;
        }
        dev.propose(&[row], count, req.shortlist.unwrap_or(false), None)?;
        ids.extend_from_slice(&dev.proposals.tokens);
        let rows = (start..ids.len())
            .map(|i| Row::from_history(slot, &ids, i))
            .collect::<Result<Vec<_>>>()?;
        dev.verify(&rows, rows.len(), Output::Greedy)?;
        let matched = dev
            .picks
            .iter()
            .zip(&dev.proposals.tokens)
            .take_while(|(a, b)| a == b)
            .count();
        drafted += count;
        accepted += matched;
        dev.commit(&[(matched + 1) as i32])?;
        ids.truncate(start + 1 + matched);
        ids.push(dev.picks[matched]);
        if let Some(i) = ids[start + 1..]
            .iter()
            .position(|x| [248044, 248046].contains(x))
        {
            ids.truncate(start + 2 + i);
        }
    }
    let seconds = decode.elapsed().as_secs_f64();
    dev.clear(slot)?;
    Ok(
        json!({"text":tok.decode(&ids[n..]),"ids":&ids[n..],"input_ids":&ids[..n.min(128)],"prefill_s":prefill,
              "drafted":drafted,"accepted":accepted,"prompt_tokens":n,"decode_s":seconds,"tokens_per_second":(ids.len()-n-1) as f64/seconds}),
    )
}

pub fn execute(format: crate::weights::Format, gpu: &str) -> Result<()> {
    let t = Instant::now();
    let args: Vec<_> = std::env::args().collect();
    ensure!(args.len() == 3, "usage: {gpu}-eval IMAGE TOKENIZER_DIR");
    let parse = |k: &str, d: usize| {
        std::env::var(format!("{gpu}_{k}"))
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    let tok_path = args[2].clone();
    let tokenizer = std::thread::spawn(move || Qwen4Tokenizer::from_dir(tok_path));
    let drafting = parse("DFLASH", 1) != 0;
    let precision = std::env::var(format!("{gpu}_KV_DTYPE")).ok();
    let mut dev = Device::open_for(
        Path::new(&args[1]),
        2,
        parse("CAPACITY", 65536),
        parse("CHUNK", 2048),
        parse("GRAPHS", 1) != 0,
        drafting,
        (format, format.cache(precision.as_deref())?),
    )?;
    let tok = tokenizer.join().ok().context("tokenizer thread failed")??;
    if drafting {
        dev.set_shortlist(&tok.build_qwen4_wide_shortlist())?;
    }
    eprintln!(
        "ready_s={:.6} device_bytes={}",
        t.elapsed().as_secs_f64(),
        dev.bytes
    );
    for line in io::stdin().lock().lines() {
        println!("{}", run(serde_json::from_str(&line?)?, &mut dev, &tok)?);
    }
    Ok(())
}
