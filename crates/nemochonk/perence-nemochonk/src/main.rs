use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
#[cfg(feature = "cuda")]
use std::time::Instant;

use anyhow::{Context, Result, bail};
#[cfg(feature = "cuda")]
use tracing::info;

use nemochonk_core::KvCacheDType;
use perence_nemochonk::scheduler::SchedulerHandle;
use perence_nemochonk::server::{NemoChonkServer, bind_and_serve};
use perence_nemochonk::tokenizer::TekkenTokenizer;

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let mut args = std::env::args().skip(1);
    let mut bind = "127.0.0.1:18605".to_string();
    let mut ncbin: Option<PathBuf> = None;
    let mut cubin: Option<PathBuf> = None;
    let mut tekken: Option<PathBuf> = None;
    let mut served_model_name = "NemoChonk-Nano-95B-A7B-NVFP4".to_string();
    let mut max_seq_len = 1_048_576usize;
    let mut max_concurrent_slots = 64usize;
    let mut max_prefill_chunk = 2048usize;
    let mut kv_dtype = KvCacheDType::Fp8E4M3;
    let mut mtp_enabled = true;
    let mut green_ctx_enabled = true;
    let mut l2_arena_mib = 12usize;
    let mut mock = false;
    let mut verify_parity = false;

    while let Some(a) = args.next() {
        match a.as_str() {
            "--bind" => bind = args.next().context("--bind")?,
            "--ncbin" => ncbin = Some(PathBuf::from(args.next().context("--ncbin")?)),
            "--cubin" => cubin = Some(PathBuf::from(args.next().context("--cubin")?)),
            "--tekken" => tekken = Some(PathBuf::from(args.next().context("--tekken")?)),
            "--served-model-name" => served_model_name = args.next().context("--served-model-name")?,
            "--max-seq-len" => max_seq_len = args.next().context("--max-seq-len")?.parse()?,
            "--max-concurrent-slots" => {
                max_concurrent_slots = args.next().context("--max-concurrent-slots")?.parse()?;
            }
            "--max-prefill-chunk" => {
                max_prefill_chunk = args.next().context("--max-prefill-chunk")?.parse()?;
            }
            "--kv-dtype" => {
                kv_dtype = match args.next().context("--kv-dtype")?.as_str() {
                    "fp8" => KvCacheDType::Fp8E4M3,
                    "bf16" => KvCacheDType::Bf16,
                    other => bail!("unsupported --kv-dtype '{other}' (only fp8|bf16 allowed)"),
                };
            }
            "--no-mtp" => mtp_enabled = false,
            "--no-green-ctx" => green_ctx_enabled = false,
            "--l2-arena-mib" => l2_arena_mib = args.next().context("--l2-arena-mib")?.parse()?,
            "--mock" => mock = true,
            "--verify-parity" => verify_parity = true,
            other => bail!("unknown argument '{other}'"),
        }
    }

    let tokenizer = if let Some(ref tk_path) = tekken {
        Arc::new(TekkenTokenizer::from_file(tk_path)?)
    } else if mock {
        Arc::new(TekkenTokenizer::synthetic_for_test())
    } else {
        bail!("missing --tekken <tekken.json>");
    };

    if mock {
        let scheduler = SchedulerHandle::spawn_mock();
        let addr: SocketAddr = bind.parse()?;
        return bind_and_serve(
            addr,
            NemoChonkServer {
                served_model_name,
                tokenizer,
                scheduler,
            },
        )
        .await;
    }

    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            ncbin,
            cubin,
            max_seq_len,
            max_concurrent_slots,
            max_prefill_chunk,
            kv_dtype,
            mtp_enabled,
            green_ctx_enabled,
            l2_arena_mib,
            verify_parity,
        );
        bail!("built without --features cuda (pass --mock for CPU testing)");
    }

    #[cfg(feature = "cuda")]
    {
        use nemochonk_model::gpu_engine::{EngineOptions, NemoChonkGpuEngine};

        let ncbin_path = ncbin.context("missing --ncbin <file.ncbin>")?;
        let cubin_path = cubin.context("missing --cubin <nemochonk_sm121a.cubin>")?;
        let opts = EngineOptions {
            max_seq_len,
            max_concurrent_slots,
            max_prefill_chunk,
            main_kv_dtype: kv_dtype,
            mtp_enabled,
            green_ctx_enabled,
            l2_arena_bytes: l2_arena_mib * 1024 * 1024,
            ..EngineOptions::default()
        };
        let mut engine = NemoChonkGpuEngine::load(&ncbin_path, &cubin_path, opts)?;

        if verify_parity {
            run_verify_parity(&mut engine, &tokenizer)?;
            return Ok(());
        }

        info!(
            weights_s = format!("{:.2}", engine.boot_timings.weights_load_s),
            ready_s = format!("{:.2}", engine.boot_timings.ready_s),
            green_pairs = ?engine.boot_timings.green_pairs_ready,
            cublaslt = engine.boot_timings.cublaslt_active,
            "launching perence-nemochonk live server"
        );
        let scheduler = SchedulerHandle::spawn_gpu(engine);
        let addr: SocketAddr = bind.parse()?;
        bind_and_serve(
            addr,
            NemoChonkServer {
                served_model_name,
                tokenizer,
                scheduler,
            },
        )
        .await
    }
}

#[cfg(feature = "cuda")]
fn run_verify_parity(
    engine: &mut nemochonk_model::gpu_engine::NemoChonkGpuEngine,
    tok: &TekkenTokenizer,
) -> Result<()> {
    let prompts: [(&str, Vec<u32>); 3] = [
        (
            "greeting_low",
            vec![
                1, 17, 8683, 1907, 30469, 1046, 18, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557,
                1418, 2358, 23665, 37, 3, 25415, 1033, 4,
            ],
        ),
        (
            "multi_turn_low",
            vec![
                1, 17, 60121, 18, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665,
                37, 3, 1081, 1049, 4, 1065, 1049, 2, 3, 1081, 1050, 4,
            ],
        ),
        (
            "tools_weather",
            vec![
                1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37, 3, 54892,
                1320, 13125, 1063, 4,
            ],
        ),
    ];

    println!("=== SM121a ENGINE LOGIT PARITY CHECK ===");
    for (name, ids) in &prompts {
        let slot = engine.alloc_slot()?;
        let t0 = Instant::now();
        let logits = engine.prefill_full(slot, ids)?;
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut ranked: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top5_ids: Vec<usize> = ranked.iter().take(5).map(|x| x.0).collect();
        let top5_vals: Vec<f32> = ranked.iter().take(5).map(|x| (x.1 * 10000.0).round() / 10000.0).collect();
        println!("{name}: prefill={prefill_ms:.1}ms top5_ids={top5_ids:?} top5_vals={top5_vals:?}");
        engine.free_slot(slot);
    }

    let test_prompt = &prompts[0].1;

    engine.opts.mtp_enabled = false;
    let slot_off = engine.alloc_slot()?;
    let logits0 = engine.prefill_full(slot_off, test_prompt)?;
    let mut tok0 = argmax(&logits0);
    let mut seq_off = vec![tok0];
    let t_off = Instant::now();
    for _ in 1..64 {
        let next = engine.decode_batch_greedy(&[(slot_off, tok0)], false)?[0];
        seq_off.push(next);
        tok0 = next;
        if tok0 == nemochonk_core::EOS_TOKEN_ID {
            break;
        }
    }
    let dt_off = t_off.elapsed().as_secs_f64();
    let tps_off = (seq_off.len().saturating_sub(1) as f64) / dt_off.max(1e-6);
    if let Ok((full_id, bnb_id, eval_rows, tot_rows, zero_pct)) = engine.check_bnb_lm_head_parity() {
        let skip_pct = if tot_rows > 0 {
            100.0 * (1.0 - eval_rows as f64 / tot_rows as f64)
        } else {
            0.0
        };
        println!(
            "NVFP4-R4 B&B LM HEAD PARITY: full_id={full_id} bnb_id={bnb_id} exact={} eval={eval_rows}/{tot_rows} (skipped={skip_pct:.2}%) | MOE clamped_relu2 exact_zeros={zero_pct:.2}%",
            full_id == bnb_id
        );
    }
    engine.free_slot(slot_off);
    println!(
        "\nMTP OFF: {} tokens in {:.3}s = {:.2} tok/s\nids={:?}\ntext={:?}",
        seq_off.len(),
        dt_off,
        tps_off,
        &seq_off[..seq_off.len().min(24)],
        tok.decode(&seq_off, false)
    );

    engine.opts.mtp_enabled = true;
    engine.opts.mtp_adaptive = false;
    engine.opts.mtp_depth = 3;
    let slot_on = engine.alloc_slot()?;
    let logits1 = engine.prefill_full(slot_on, test_prompt)?;
    let mut cur = argmax(&logits1);
    let mut seq_on = vec![cur];
    let t_on = Instant::now();
    let mut steps = 0usize;
    let mut accepted_drafts = 0usize;
    let mut proposed_drafts = 0usize;
    while seq_on.len() < seq_off.len() {
        let out = engine.decode_speculative_mtp_c1(slot_on, cur, true, argmax)?;
        steps += 1;
        proposed_drafts += out.proposed_drafts;
        accepted_drafts += out.accepted_drafts;
        for &id in &out.accepted_tokens {
            if seq_on.len() < seq_off.len() {
                seq_on.push(id);
                cur = id;
                if id == nemochonk_core::EOS_TOKEN_ID {
                    break;
                }
            }
        }
        if cur == nemochonk_core::EOS_TOKEN_ID {
            break;
        }
    }
    let dt_on = t_on.elapsed().as_secs_f64();
    let tps_on = (seq_on.len().saturating_sub(1) as f64) / dt_on.max(1e-6);
    let exact_match = seq_off == seq_on;
    engine.free_slot(slot_on);
    println!(
        "\nMTP ON (depth=3): {} tokens in {:.3}s = {:.2} tok/s (steps={}, avg_emit={:.2}, draft_acc={:.1}%, LOSSLESS_EXACT_MATCH={})\nids={:?}\ntext={:?}",
        seq_on.len(),
        dt_on,
        tps_on,
        steps,
        (seq_on.len().saturating_sub(1) as f64) / (steps.max(1) as f64),
        if proposed_drafts > 0 { 100.0 * accepted_drafts as f64 / proposed_drafts as f64 } else { 0.0 },
        exact_match,
        &seq_on[..seq_on.len().min(24)],
        tok.decode(&seq_on, false)
    );

    let btree_prompt = perence_nemochonk::chat_template::render_chat_tokens(
        tok,
        &[perence_nemochonk::chat_template::ChatMessage {
            role: "user".into(),
            content: Some(
                "Explain in detail how B-tree page splits preserve balanced lookup latency on NVMe SSDs.".into(),
            ),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }],
        None,
        nemochonk_core::ReasoningEffort::Low,
    );
    println!("\n=== 256-TOK C=1 DECODE SWEEP (prompt={} tok) ===", btree_prompt.len());
    engine.opts.mtp_enabled = false;
    let s0 = engine.alloc_slot()?;
    let l0 = engine.prefill_full(s0, &btree_prompt)?;
    let mut cur0 = argmax(&l0);
    let mut ref256 = vec![cur0];
    let t0 = Instant::now();
    for _ in 1..256 {
        let nxt = engine.decode_batch_greedy(&[(s0, cur0)], false)?[0];
        ref256.push(nxt);
        cur0 = nxt;
        if cur0 == nemochonk_core::EOS_TOKEN_ID {
            break;
        }
    }
    let dt0 = t0.elapsed().as_secs_f64();
    println!(
        "  MTP OFF:       {} tok in {:.3}s = {:.2} tok/s ({:.2} ms/tok)\n  prompt_decoded={:?}\n  ref256_text={:?}",
        ref256.len(),
        dt0,
        (ref256.len().saturating_sub(1) as f64) / dt0,
        dt0 * 1000.0 / (ref256.len().saturating_sub(1).max(1) as f64),
        tok.decode(&btree_prompt, false),
        tok.decode(&ref256[..ref256.len().min(60)], false),
    );
    engine.free_slot(s0);

    for &(depth, shortlist, fp8_draft) in &[
        (1usize, 32_768i32, false),
        (2, 32_768, false),
        (3, 32_768, false),
    ] {
        engine.opts.mtp_enabled = true;
        engine.opts.mtp_adaptive = false;
        engine.opts.mtp_depth = depth;
        engine.opts.draft_shortlist_vocab = shortlist;
        engine.opts.mtp_use_fp8_lm_head = fp8_draft;
        let s1 = engine.alloc_slot()?;
        let l1 = engine.prefill_full(s1, &btree_prompt)?;
        let mut cur1 = argmax(&l1);
        let mut out1 = vec![cur1];
        let mut st = 0usize;
        let mut acc = 0usize;
        let mut prop = 0usize;
        let mut k_hits = [0usize; 3];
        let t1 = Instant::now();
        while out1.len() < ref256.len() {
            let r = engine.decode_speculative_mtp_c1(s1, cur1, true, argmax)?;
            st += 1;
            prop += r.proposed_drafts;
            acc += r.accepted_drafts;
            for (k, h) in k_hits.iter_mut().enumerate().take(depth) {
                if r.accepted_drafts > k {
                    *h += 1;
                }
            }
            for &id in &r.accepted_tokens {
                if out1.len() < ref256.len() {
                    out1.push(id);
                    cur1 = id;
                    if id == nemochonk_core::EOS_TOKEN_ID {
                        break;
                    }
                }
            }
            if cur1 == nemochonk_core::EOS_TOKEN_ID {
                break;
            }
        }
        let dt1 = t1.elapsed().as_secs_f64();
        let emitted = out1.len().saturating_sub(1) as f64;
        let first_diff = out1.iter().zip(ref256.iter()).position(|(a, b)| a != b);
        let st_f = st.max(1) as f64;
        println!(
            "  MTP d={} v={:6} fp8={:5}: {} tok in {:.3}s = {:.2} tok/s ({:.2} ms/step, avg_emit={:.2}, acc={:.1}%, k0={:.0}% k1={:.0}% k2={:.0}%, exact={}, first_diff={:?})",
            depth,
            shortlist,
            fp8_draft,
            out1.len(),
            dt1,
            emitted / dt1,
            dt1 * 1000.0 / st_f,
            emitted / st_f,
            if prop > 0 { 100.0 * acc as f64 / prop as f64 } else { 0.0 },
            100.0 * k_hits[0] as f64 / st_f,
            100.0 * k_hits[1] as f64 / st_f,
            100.0 * k_hits[2] as f64 / st_f,
            out1 == ref256,
            first_diff,
        );
        engine.free_slot(s1);
    }

    for &(label, text) in &[
        (
            "prose_none",
            "Explain in detail how B-tree page splits preserve balanced lookup latency on NVMe SSDs.",
        ),
        (
            "rust_code_none",
            "Write a clean, idiomatic Rust implementation of a generic thread-safe LRU cache with O(1) get and put.",
        ),
    ] {
        let pr = perence_nemochonk::chat_template::render_chat_tokens(
            tok,
            &[perence_nemochonk::chat_template::ChatMessage {
                role: "user".into(),
                content: Some(text.into()),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            }],
            None,
            nemochonk_core::ReasoningEffort::None,
        );
        println!("\n=== 256-TOK {} (prompt={} tok) ===", label, pr.len());
        engine.opts.mtp_use_fp8_lm_head = false;
        engine.opts.draft_shortlist_vocab = 32_768;
        for &depth in &[1usize, 2, 3] {
            engine.opts.mtp_enabled = true;
            engine.opts.mtp_depth = depth;
            let s1 = engine.alloc_slot()?;
            let l1 = engine.prefill_full(s1, &pr)?;
            let mut cur1 = argmax(&l1);
            let mut out1 = vec![cur1];
            let mut st = 0usize;
            let mut acc = 0usize;
            let mut prop = 0usize;
            let mut k_hits = [0usize; 3];
            let t1 = Instant::now();
            while out1.len() < 256 {
                let r = engine.decode_speculative_mtp_c1(s1, cur1, true, argmax)?;
                st += 1;
                prop += r.proposed_drafts;
                acc += r.accepted_drafts;
                for (k, h) in k_hits.iter_mut().enumerate().take(depth) {
                    if r.accepted_drafts > k {
                        *h += 1;
                    }
                }
                for &id in &r.accepted_tokens {
                    if out1.len() < 256 {
                        out1.push(id);
                        cur1 = id;
                        if id == nemochonk_core::EOS_TOKEN_ID {
                            break;
                        }
                    }
                }
                if cur1 == nemochonk_core::EOS_TOKEN_ID {
                    break;
                }
            }
            let dt1 = t1.elapsed().as_secs_f64();
            let emitted = out1.len().saturating_sub(1) as f64;
            let st_f = st.max(1) as f64;
            println!(
                "  MTP d={} v=32768: {} tok in {:.3}s = {:.2} tok/s ({:.2} ms/step, avg_emit={:.2}, acc={:.1}%, k0={:.0}% k1={:.0}% k2={:.0}%)",
                depth,
                out1.len(),
                dt1,
                emitted / dt1,
                dt1 * 1000.0 / st_f,
                emitted / st_f,
                if prop > 0 { 100.0 * acc as f64 / prop as f64 } else { 0.0 },
                100.0 * k_hits[0] as f64 / st_f,
                100.0 * k_hits[1] as f64 / st_f,
                100.0 * k_hits[2] as f64 / st_f,
            );
            engine.free_slot(s1);
        }
    }

    println!("\n=== CONCURRENCY DECODE SWEEP (C=4..64) & 2048-TOK PREFILL ===");
    engine.opts.mtp_enabled = false;
    let p2048: Vec<u32> = (0..2048).map(|i| 1050 + (i % 500) as u32).collect();
    let sp = engine.alloc_slot()?;
    let tp0 = Instant::now();
    let _ = engine.prefill_full(sp, &p2048)?;
    let dtp = tp0.elapsed().as_secs_f64();
    let (fp4_ok, fp4_fail) = engine.cublaslt_fp4_stats();
    println!(
        "  Prefill 2048 tok: {:.1} ms ({:.1} tok/s) | cuBLASLt FP4 ok={} fail={}",
        dtp * 1000.0,
        2048.0 / dtp,
        fp4_ok,
        fp4_fail
    );
    engine.free_slot(sp);

    for &c in &[4usize, 8, 16, 32, 64] {
        let mut slots = Vec::with_capacity(c);
        let mut cur_toks = Vec::with_capacity(c);
        for _ in 0..c {
            let sl = engine.alloc_slot()?;
            let lg = engine.prefill_full(sl, &prompts[0].1)?;
            slots.push(sl);
            cur_toks.push(argmax(&lg));
        }
        for _ in 0..2 {
            let batch: Vec<(usize, u32)> = slots.iter().copied().zip(cur_toks.iter().copied()).collect();
            cur_toks = engine.decode_batch_greedy(&batch, false)?;
        }
        let steps_c = 16usize;
        let tc = Instant::now();
        for _ in 0..steps_c {
            let batch: Vec<(usize, u32)> = slots.iter().copied().zip(cur_toks.iter().copied()).collect();
            cur_toks = engine.decode_batch_greedy(&batch, false)?;
        }
        let dtc = tc.elapsed().as_secs_f64();
        let agg = (c * steps_c) as f64 / dtc;
        println!(
            "  C={:2}: agg={:6.1} tok/s ({:5.2} tok/s/user, {:.2} ms/step)",
            c,
            agg,
            agg / c as f64,
            dtc * 1000.0 / steps_c as f64
        );
        for sl in slots {
            engine.free_slot(sl);
        }
    }

    Ok(())
}

#[cfg(feature = "cuda")]
fn argmax(logits: &[f32]) -> u32 {
    let mut bi = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > bv {
            bv = v;
            bi = i;
        }
    }
    bi as u32
}
