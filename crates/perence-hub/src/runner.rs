use anyhow::{Context, Result, bail};
use std::collections::BTreeMap;
use std::process::Stdio;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;
use tokio::process::Command;

pub struct RunnerConfig {
    pub hub_url: String,
    pub name: String,
    pub engine: String,
    pub model: String,
    pub node_id: String,
    pub tags: Vec<String>,
    pub command: Vec<String>,
}

/// Detect phase markers in benchmark output lines:
/// - `=== TTFT 40K ===`
/// - `[PHASE] C=16`
/// - `PHASE: Decode 40K`
/// - `## Warmup`
pub fn detect_phase_marker(line: &str) -> Option<String> {
    let t = line.trim();
    if let Some(rest) = t.strip_prefix("===").and_then(|s| s.strip_suffix("===")) {
        let name = rest.trim();
        if !name.is_empty() {
            return Some(name.to_string());
        }
    }
    if let Some(rest) = t.strip_prefix("[PHASE]") {
        let name = rest.trim();
        if !name.is_empty() {
            return Some(name.to_string());
        }
    }
    if let Some(rest) = t.strip_prefix("PHASE:") {
        let name = rest.trim();
        if !name.is_empty() {
            return Some(name.to_string());
        }
    }
    if let Some(rest) = t.strip_prefix("## ") {
        let name = rest.trim();
        if !name.is_empty() {
            return Some(name.to_string());
        }
    }
    // Stage 3 / benchmark section headers like `[1/9] TTFT ladder` or `--- [7/9] Cancellations ---`
    let stripped_dashes = t
        .strip_prefix("---")
        .and_then(|s| s.strip_suffix("---"))
        .map(str::trim)
        .unwrap_or(t);
    if let Some(after_open) = stripped_dashes.strip_prefix('[')
        && let Some((badge, tail)) = after_open.split_once(']')
        && badge.contains('/')
        && badge.chars().all(|c| c.is_ascii_digit() || c == '/')
    {
        let title = tail.trim().trim_end_matches("...").trim();
        if !title.is_empty() {
            return Some(format!("{badge} {title}"));
        }
    }
    None
}

/// Extract numeric metrics from:
/// - `PERENCE_METRICS_JSON:{...}` or a standalone JSON object
/// - `basalt-bench` summary table rows (`| pp16384 | 32009 ± 12 | ...`, `| tg conv | 558 ± 7 | ...`)
/// - `stage3_h2h_suite.py` concurrency lines (`C=16: median 1307.6 tok/s ...`)
pub fn extract_metrics_from_line(line: &str) -> Option<BTreeMap<String, f64>> {
    let t = line.trim();
    if let Some(rest) = t.strip_prefix("PERENCE_METRICS_JSON:") {
        return parse_json_metrics(rest.trim());
    }
    if t.starts_with('{') && t.ends_with('}') {
        return parse_json_metrics(t);
    }
    if t.starts_with('|') && t.ends_with('|') {
        let cols: Vec<&str> = t.split('|').map(str::trim).filter(|s| !s.is_empty()).collect();
        if cols.len() >= 2 {
            let key = match cols[0] {
                "pp16384" => Some("pp16384_tps"),
                "tg conv" => Some("tg_conv_tps"),
                "tg struct" => Some("tg_struct_tps"),
                "tg prose" => Some("tg_prose_tps"),
                _ => None,
            };
            if let Some(metric_key) = key
                && let Some(val) = cols[1]
                    .split_whitespace()
                    .next()
                    .and_then(|n| n.parse::<f64>().ok())
            {
                let mut m = BTreeMap::new();
                m.insert(metric_key.to_string(), val);
                return Some(m);
            }
        }
    }
    if let Some(after_c) = t.strip_prefix("C=")
        && let Some((c_str, rest)) = after_c.split_once(':')
        && c_str.chars().all(|c| c.is_ascii_digit())
        && !c_str.is_empty()
        && let Some(before_tps) = rest.split("tok/s").next()
        && let Some(val) = before_tps
            .split_whitespace()
            .rev()
            .find_map(|tok| tok.trim_matches(|c: char| !c.is_ascii_digit() && c != '.').parse::<f64>().ok())
    {
        let mut m = BTreeMap::new();
        m.insert(format!("c{c_str}_tps"), val);
        return Some(m);
    }
    None
}

fn parse_json_metrics(json_str: &str) -> Option<BTreeMap<String, f64>> {
    let val: serde_json::Value = serde_json::from_str(json_str).ok()?;
    let obj = val.as_object()?;
    let mut metrics = BTreeMap::new();
    for (k, v) in obj {
        if let Some(num) = v.as_f64() {
            metrics.insert(k.clone(), num);
        }
    }
    if metrics.is_empty() {
        None
    } else {
        Some(metrics)
    }
}

pub async fn run_benchmark_command(mut cfg: RunnerConfig) -> Result<i32> {
    if cfg.command.is_empty() {
        bail!("no command provided after `--`");
    }

    if cfg.node_id.is_empty() || cfg.node_id.eq_ignore_ascii_case("auto") {
        if let Ok(disc) = http_get_json(&cfg.hub_url, "/api/discover").await
            && let Some(id) = disc.get("default_node_id").and_then(|v| v.as_str())
        {
            cfg.node_id = id.to_string();
        } else {
            cfg.node_id = "local-node".to_string();
        }
    }

    let start_resp: serde_json::Value = http_post_json(
        &cfg.hub_url,
        "/api/runs",
        &serde_json::json!({
            "name": cfg.name,
            "engine": cfg.engine,
            "model": cfg.model,
            "node_id": cfg.node_id,
            "tags": cfg.tags,
        }),
    )
    .await
    .context("start run on hub")?;

    let run_id = start_resp
        .get("id")
        .and_then(|v| v.as_str())
        .context("hub did not return run id")?
        .to_string();

    let mut child = Command::new(&cfg.command[0])
        .args(&cfg.command[1..])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("spawn command {}", cfg.command[0]))?;

    let stdout = child.stdout.take().expect("stdout piped");
    let stderr = child.stderr.take().expect("stderr piped");

    let (line_tx, mut line_rx) = tokio::sync::mpsc::channel::<(bool, String)>(256);

    let tx_out = line_tx.clone();
    let t_out = tokio::spawn(async move {
        let mut reader = BufReader::new(stdout).lines();
        while let Ok(Some(line)) = reader.next_line().await {
            println!("{line}");
            let _ = tx_out.send((false, line)).await;
        }
    });

    let tx_err = line_tx.clone();
    let t_err = tokio::spawn(async move {
        let mut reader = BufReader::new(stderr).lines();
        while let Ok(Some(line)) = reader.next_line().await {
            eprintln!("{line}");
            let _ = tx_err.send((true, line)).await;
        }
    });
    drop(line_tx);

    let mut collected_metrics = BTreeMap::new();
    while let Some((is_err, line)) = line_rx.recv().await {
        if let Some(phase) = detect_phase_marker(&line) {
            let _ = http_post_json(
                &cfg.hub_url,
                &format!("/api/runs/{run_id}/phase"),
                &serde_json::json!({ "name": phase }),
            )
            .await;
        }
        if let Some(m) = extract_metrics_from_line(&line) {
            collected_metrics.extend(m);
        }
        let level_override = if is_err && !line.contains("INFO") && !line.contains("WARN") {
            Some("WARN")
        } else {
            None
        };
        let _ = http_post_json(
            &cfg.hub_url,
            &format!("/api/runs/{run_id}/log"),
            &serde_json::json!({
                "line": line,
                "source": "benchmark",
                "level": level_override,
                "node_id": cfg.node_id,
            }),
        )
        .await;
    }

    let _ = t_out.await;
    let _ = t_err.await;
    let status = child.wait().await?;
    let code = status.code().unwrap_or(1);
    let final_status = if status.success() { "completed" } else { "failed" };

    let _ = http_post_json(
        &cfg.hub_url,
        &format!("/api/runs/{run_id}/complete"),
        &serde_json::json!({
            "status": final_status,
            "metrics": collected_metrics,
        }),
    )
    .await;

    Ok(code)
}

pub async fn http_get_json(base_url: &str, path: &str) -> Result<serde_json::Value> {
    let stripped = base_url
        .strip_prefix("http://")
        .unwrap_or(base_url)
        .trim_end_matches('/');
    let host_port = if stripped.contains(':') {
        stripped.to_string()
    } else {
        format!("{stripped}:80")
    };

    let req = format!("GET {path} HTTP/1.1\r\nHost: {host_port}\r\nConnection: close\r\n\r\n");
    let mut stream = TcpStream::connect(&host_port)
        .await
        .with_context(|| format!("connect to hub {host_port}"))?;
    stream.write_all(req.as_bytes()).await?;
    stream.flush().await?;

    let mut resp = Vec::new();
    stream.read_to_end(&mut resp).await?;
    let resp_str = String::from_utf8_lossy(&resp);
    let Some((headers, resp_body)) = resp_str.split_once("\r\n\r\n") else {
        bail!("invalid HTTP response from hub");
    };
    let status_line = headers.lines().next().unwrap_or("");
    let status_code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(500);
    if status_code >= 400 {
        bail!("hub returned HTTP {status_code}: {resp_body}");
    }
    if resp_body.trim().is_empty() {
        Ok(serde_json::Value::Null)
    } else {
        Ok(serde_json::from_str(resp_body).unwrap_or(serde_json::Value::Null))
    }
}

pub async fn http_post_json(
    base_url: &str,
    path: &str,
    body: &serde_json::Value,
) -> Result<serde_json::Value> {
    let stripped = base_url
        .strip_prefix("http://")
        .unwrap_or(base_url)
        .trim_end_matches('/');
    let host_port = if stripped.contains(':') {
        stripped.to_string()
    } else {
        format!("{stripped}:80")
    };

    let payload = serde_json::to_vec(body)?;
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {host_port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        payload.len()
    );

    let mut stream = TcpStream::connect(&host_port)
        .await
        .with_context(|| format!("connect to hub {host_port}"))?;
    stream.write_all(req.as_bytes()).await?;
    stream.write_all(&payload).await?;
    stream.flush().await?;

    let mut resp = Vec::new();
    stream.read_to_end(&mut resp).await?;
    let resp_str = String::from_utf8_lossy(&resp);
    let Some((headers, resp_body)) = resp_str.split_once("\r\n\r\n") else {
        bail!("invalid HTTP response from hub");
    };
    let status_line = headers.lines().next().unwrap_or("");
    let status_code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(500);
    if status_code >= 400 {
        bail!("hub returned HTTP {status_code}: {resp_body}");
    }
    if resp_body.trim().is_empty() {
        Ok(serde_json::Value::Null)
    } else {
        Ok(serde_json::from_str(resp_body).unwrap_or(serde_json::Value::Null))
    }
}
