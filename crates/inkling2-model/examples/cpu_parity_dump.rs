use inkling2_model::cpu_ref::{forward_token, SequenceState};
use inkling2_model::CpuWeights;

fn top5(logits: &[f32]) -> Vec<(usize, f32)> {
    let mut ids: Vec<usize> = (0..logits.len()).collect();
    ids.sort_by(|&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    ids.truncate(5);
    ids.into_iter().map(|i| (i, logits[i])).collect()
}

fn stats(h: &[f32]) -> (f32, f32) {
    let mean = h.iter().sum::<f32>() / h.len() as f32;
    let absmax = h.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    (mean, absmax)
}

fn main() {
    let dir = std::env::var("INKLING2_MODEL_DIR").expect("INKLING2_MODEL_DIR set");
    let arg = std::env::args().nth(1).expect("comma-separated token ids");
    let tokens: Vec<usize> = arg
        .split(',')
        .map(|s| s.trim().parse::<usize>().expect("token id"))
        .collect();
    let ckpt = inkling2_weights::InklingCheckpoint::open(std::path::Path::new(&dir))
        .expect("open checkpoint");
    let weights = CpuWeights::from_checkpoint(&ckpt).expect("load cpu weights");
    if let Ok(path) = std::env::var("CPU_EXPERT0_OUT") {
        let per = weights.cfg.intermediate * weights.cfg.hidden;
        let mut bytes: Vec<u8> = Vec::new();
        for src in [
            &weights.layers[0].experts_gate[..per],
            &weights.layers[0].experts_up[..per],
            &weights.layers[0].experts_down[..per],
        ] {
            for v in src {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        std::fs::write(&path, bytes).expect("write expert dump");
        eprintln!("wrote {path}");
    }
    let mut state = SequenceState::new(&weights.cfg);
    let mut last_logits: Vec<f32> = Vec::new();
    let mut last_visits: Vec<Vec<f32>> = Vec::new();
    for &tok in &tokens {
        let pos = state.seq_len;
        let out = forward_token(&weights, &mut state, tok, pos, usize::MAX, None)
            .expect("cpu prefill step");
        last_logits = out.logits;
        last_visits = out.visit_hiddens;
    }
    for (v, h) in last_visits.iter().enumerate() {
        let (mean, absmax) = stats(h);
        println!(
            "visit {v} mean={mean:.6} absmax={absmax:.4} first4={:?}",
            &h[..4.min(h.len())]
        );
    }
    if let Ok(path) = std::env::var("CPU_VISITS_OUT") {
        let mut bytes: Vec<u8> = Vec::new();
        for h in &last_visits {
            for v in h {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        for v in &last_logits {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(&path, bytes).expect("write visits dump");
        eprintln!("wrote {path}");
    }
    print!("cpu_parity token0_top5:");
    for (id, logit) in top5(&last_logits) {
        print!(" ({id},{logit:.6})");
    }
    println!();
    let mut cur = top5(&last_logits)[0].0;
    let mut generated = Vec::new();
    for _ in 0..16 {
        let pos = state.seq_len;
        let out = forward_token(&weights, &mut state, cur, pos, usize::MAX, None)
            .expect("cpu decode step");
        cur = inkling2_model::argmax_lowest(&out.logits);
        generated.push(cur);
    }
    println!(
        "cpu_parity generated_ids={}",
        generated
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",")
    );
}
