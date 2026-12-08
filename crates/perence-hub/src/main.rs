use anyhow::{Result, bail};
use perence_hub::api::{HubState, build_hub_router};
use perence_hub::collector::NodeManager;
use perence_hub::runner::{RunnerConfig, run_benchmark_command};
use perence_hub::store::HubStore;
use perence_hub::types::{HubEvent, NodeSpec, NodeTransport};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::{Mutex, RwLock, broadcast};
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        return run_serve(&[]).await;
    }

    match args[1].as_str() {
        "serve" => run_serve(&args[2..]).await,
        "run" => {
            let code = run_cli_benchmark(&args[2..]).await?;
            std::process::exit(code);
        }
        "--help" | "-h" => {
            print_help();
            Ok(())
        }
        _ => run_serve(&args[1..]).await,
    }
}

fn print_help() {
    println!(
        "perence-hub serve [--bind 127.0.0.1:7777] [--ui-dir web/PerenceUI/dist] [--runs-dir ~/.perence-ui/runs] [--local-probe] [--node ID=ws://host:port/ws | ID=ssh://user@host?key=...&remote_port=7788]..."
    );
    println!(
        "perence-hub run --hub http://127.0.0.1:7777 --name RUN --node NODE [--engine perence] [--model MODEL] [--tag TAG]... -- <command...>"
    );
}

async fn run_serve(args: &[String]) -> Result<()> {
    let mut bind: SocketAddr = "127.0.0.1:7777".parse()?;
    let mut ui_dir: Option<PathBuf> = Some(PathBuf::from("web/PerenceUI/dist"));
    let mut runs_dir = default_runs_dir();
    let mut local_probe = false;
    let mut node_specs: Vec<NodeSpec> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--bind" if i + 1 < args.len() => {
                bind = args[i + 1].parse()?;
                i += 2;
            }
            "--ui-dir" if i + 1 < args.len() => {
                ui_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--runs-dir" if i + 1 < args.len() => {
                runs_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--local-probe" => {
                local_probe = true;
                i += 1;
            }
            "--node" if i + 1 < args.len() => {
                node_specs.push(parse_node_arg(&args[i + 1])?);
                i += 2;
            }
            other => bail!("unknown serve argument: {other}"),
        }
    }

    let store = Arc::new(RwLock::new(HubStore::new(runs_dir)?));
    let (tx, _) = broadcast::channel::<HubEvent>(512);
    let manager = Arc::new(Mutex::new(NodeManager::new(store.clone(), tx.clone())));

    if local_probe {
        let local_id = local_hostname();
        manager
            .lock()
            .await
            .add_node(NodeSpec {
                id: local_id.clone(),
                label: format!("{local_id} (local)"),
                transport: NodeTransport::Local,
            })
            .await;
    }

    for spec in node_specs {
        manager.lock().await.add_node(spec).await;
    }

    let state = HubState {
        store,
        nodes: manager.clone(),
        tx,
    };

    let app = build_hub_router(state, ui_dir);
    let listener = tokio::net::TcpListener::bind(bind).await?;
    tracing::info!(bind = %bind, "perence-hub listening");
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;

    manager.lock().await.shutdown_all();
    Ok(())
}

async fn run_cli_benchmark(args: &[String]) -> Result<i32> {
    let mut hub_url = "http://127.0.0.1:7777".to_string();
    let mut name = "benchmark-run".to_string();
    let mut engine = "perence".to_string();
    let mut model = "Qwen4-35B-A3B-NVFP4".to_string();
    let mut node_id = "spark-node-1".to_string();
    let mut tags = Vec::new();
    let mut command = Vec::new();

    let mut i = 0;
    while i < args.len() {
        if args[i] == "--" {
            command = args[i + 1..].to_vec();
            break;
        }
        match args[i].as_str() {
            "--hub" if i + 1 < args.len() => {
                hub_url = args[i + 1].clone();
                i += 2;
            }
            "--name" if i + 1 < args.len() => {
                name = args[i + 1].clone();
                i += 2;
            }
            "--engine" if i + 1 < args.len() => {
                engine = args[i + 1].clone();
                i += 2;
            }
            "--model" if i + 1 < args.len() => {
                model = args[i + 1].clone();
                i += 2;
            }
            "--node" if i + 1 < args.len() => {
                node_id = args[i + 1].clone();
                i += 2;
            }
            "--tag" if i + 1 < args.len() => {
                tags.push(args[i + 1].clone());
                i += 2;
            }
            other => bail!("unknown run argument: {other}"),
        }
    }

    run_benchmark_command(RunnerConfig {
        hub_url,
        name,
        engine,
        model,
        node_id,
        tags,
        command,
    })
    .await
}

fn parse_node_arg(arg: &str) -> Result<NodeSpec> {
    let Some((id, target)) = arg.split_once('=') else {
        bail!("--node expects ID=ws://... or ID=ssh://user@host?key=...&remote_port=7788");
    };
    if target.starts_with("ws://") || target.starts_with("wss://") {
        return Ok(NodeSpec {
            id: id.to_string(),
            label: id.to_string(),
            transport: NodeTransport::Direct {
                url: target.to_string(),
            },
        });
    }
    if let Some(rest) = target.strip_prefix("ssh://") {
        let (user_host, query) = rest.split_once('?').unwrap_or((rest, ""));
        let Some((user, host)) = user_host.split_once('@') else {
            bail!("ssh target must be ssh://user@host");
        };
        let mut ssh_key = None;
        let mut remote_port = 7788u16;
        for pair in query.split('&').filter(|s| !s.is_empty()) {
            if let Some((k, v)) = pair.split_once('=') {
                match k {
                    "key" => ssh_key = Some(v.to_string()),
                    "remote_port" | "port" => remote_port = v.parse()?,
                    _ => {}
                }
            }
        }
        return Ok(NodeSpec {
            id: id.to_string(),
            label: id.to_string(),
            transport: NodeTransport::SshTunnel {
                user: user.to_string(),
                host: host.to_string(),
                ssh_key,
                remote_port,
            },
        });
    }
    bail!("unsupported node target scheme: {target}")
}

fn default_runs_dir() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
    PathBuf::from(home).join(".perence-ui").join("runs")
}

fn local_hostname() -> String {
    if let Ok(out) = std::process::Command::new("hostname").arg("-s").output() {
        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if !s.is_empty() {
            return s;
        }
    }
    "local-host".to_string()
}
