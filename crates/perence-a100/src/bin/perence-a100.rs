use std::net::{IpAddr, Ipv4Addr};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use perence_a100::{
    cache::{LIMIT, PAGE},
    device::Device,
    http::serve_with_limits,
    serve::{Config, Worker},
};
use qwen4_server::{
    json_grammar::GrammarVocab,
    qwen4_tokenizer::{QWEN4_WIDE_SHORTLIST_MAX_TOKENS, Qwen4Tokenizer},
};
use tokio::{
    net::TcpListener,
    signal::unix::{SignalKind, signal},
    sync::mpsc,
};

fn main() -> Result<()> {
    let start = Instant::now();
    run(start, perence_a100::locality::bind())
}

#[tokio::main(flavor = "multi_thread", worker_threads = 4)]
async fn run(start: Instant, local_cpus: usize) -> Result<()> {
    let mut args = std::env::args().skip(1);
    let image=args.next().context("usage: perence-a100 IMAGE TOKENIZER_DIR [--port N] [--host IP] [--slots N] [--prefixes N] [--capacity N] [--chunk N] [--active-chunk N] [--draft N] [--shortlist N] [--no-graphs] [--timings]")?;
    let dir = args.next().context("missing tokenizer directory")?;
    let mut host = IpAddr::V4(Ipv4Addr::LOCALHOST);
    let mut port = 8000u16;
    let mut chunk = 8192;
    let mut shortlist = QWEN4_WIDE_SHORTLIST_MAX_TOKENS;
    let mut graphs = true;
    let mut cfg = Config {
        slots: 64,
        prefixes: 12,
        capacity: LIMIT,
        steps: None,
        active_chunk: None,
        timings: false,
    };
    while let Some(flag) = args.next() {
        let mut value = || {
            args.next()
                .with_context(|| format!("missing value for {flag}"))
        };
        match flag.as_str() {
            "--host" => host = value()?.parse()?,
            "--port" => port = value()?.parse()?,
            "--slots" => cfg.slots = value()?.parse()?,
            "--prefixes" => cfg.prefixes = value()?.parse()?,
            "--capacity" => cfg.capacity = value()?.parse()?,
            "--chunk" => chunk = value()?.parse()?,
            "--active-chunk" => cfg.active_chunk = Some(value()?.parse()?),
            "--draft" => cfg.steps = Some(value()?.parse()?),
            "--shortlist" => shortlist = value()?.parse()?,
            "--no-graphs" => graphs = false,
            "--timings" => cfg.timings = true,
            _ => bail!("unknown flag {flag}"),
        }
    }
    ensure!(
        (1..=64).contains(&cfg.slots)
            && cfg.prefixes <= 64
            && cfg.steps.is_none_or(|n| n <= 7)
            && cfg.active_chunk.is_none_or(|v| (1..=chunk).contains(&v))
            && (cfg.slots * PAGE..=LIMIT).contains(&cfg.capacity)
            && cfg.capacity.is_multiple_of(PAGE)
            && (cfg.steps == Some(0) || cfg.slots * 8 <= chunk)
            && (shortlist == 0 || (32..=248320).contains(&shortlist)),
        "invalid slot, context, chunk or draft settings"
    );
    let draft = cfg.steps != Some(0);
    let prepared = std::thread::spawn(move || -> Result<_> {
        let tok = Arc::new(Qwen4Tokenizer::from_dir(dir)?);
        let list = if draft && shortlist == QWEN4_WIDE_SHORTLIST_MAX_TOKENS {
            tok.build_qwen4_wide_shortlist()
        } else if draft && shortlist > 0 {
            tok.build_english_json_shortlist(shortlist)
        } else {
            Vec::new()
        };
        let vocab = GrammarVocab::from_tokenizer(&tok).index_prefixes();
        Ok((tok, vocab, list))
    });
    let mut dev = Device::open(
        Path::new(&image),
        cfg.slots + cfg.prefixes,
        cfg.capacity,
        chunk,
        graphs,
        draft,
    )?;
    let (tok, vocab, mut list) = prepared.join().ok().context("tokenizer thread failed")??;
    if !list.is_empty() {
        dev.set_shortlist(&list)?;
        list.sort_unstable();
    }
    let listener = TcpListener::bind((host, port)).await?;
    let (tx, rx) = mpsc::channel(cfg.slots * 4);
    let mut term = signal(SignalKind::terminate())?;
    let mut interrupt = signal(SignalKind::interrupt())?;
    eprintln!(
        "ready_s={:.6} device_bytes={} kv_reserved_bytes={} index_reserved_bytes={} bind={} slots={} capacity={} chunk={} active_chunk={} draft={} shortlist={} graphs={} local_cpus={local_cpus}",
        start.elapsed().as_secs_f64(),
        dev.bytes,
        dev.kv_reserved,
        dev.index_reserved,
        listener.local_addr()?,
        cfg.slots,
        cfg.capacity,
        chunk,
        cfg.active_chunk
            .map_or_else(|| "auto".to_owned(), |v| v.to_string()),
        cfg.steps
            .map_or_else(|| "auto".to_owned(), |k| k.to_string()),
        list.len(),
        graphs
    );
    let mut server = tokio::spawn(serve_with_limits(
        listener,
        tok.clone(),
        tx,
        cfg.capacity,
        cfg.slots,
    ));
    let mut worker = Worker::new(dev, tok, vocab, list, cfg);
    tokio::select! {
        r=worker.run(rx)=>r?,
        r=&mut server=>r??,
        _=term.recv()=>{},
        _=interrupt.recv()=>{},
    }
    server.abort();
    Ok(())
}
