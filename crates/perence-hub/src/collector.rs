use crate::store::HubStore;
use crate::types::{HubEvent, NodeSpec, NodeTransport};
use futures_util::StreamExt;
use perence_probe::protocol::ProbeMessage;
use perence_probe::sampler::ProbeSampler;
use std::collections::HashMap;
use std::net::TcpListener;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;
use tokio::process::Command;
use tokio::sync::{RwLock, broadcast};
use tokio::task::JoinHandle;
use tokio_tungstenite::connect_async;

pub struct NodeManager {
    store: Arc<RwLock<HubStore>>,
    tx: broadcast::Sender<HubEvent>,
    tasks: HashMap<String, JoinHandle<()>>,
}

impl NodeManager {
    pub fn new(store: Arc<RwLock<HubStore>>, tx: broadcast::Sender<HubEvent>) -> Self {
        Self {
            store,
            tx,
            tasks: HashMap::new(),
        }
    }

    pub async fn add_node(&mut self, spec: NodeSpec) {
        if let Some(old) = self.tasks.remove(&spec.id) {
            old.abort();
        }
        let snap = self.store.write().await.upsert_node(spec.clone());
        let _ = self.tx.send(HubEvent::NodeStatus {
            node: Box::new(snap),
        });

        let store = self.store.clone();
        let tx = self.tx.clone();
        let node_id = spec.id.clone();
        let task_node_id = node_id.clone();
        let transport = spec.transport.clone();
        let handle = tokio::spawn(async move {
            match transport {
                NodeTransport::Local => run_local_collector(task_node_id, store, tx).await,
                NodeTransport::Direct { url } => {
                    run_ws_collector(task_node_id, url, store, tx).await
                }
                NodeTransport::SshTunnel {
                    user,
                    host,
                    ssh_port,
                    ssh_key,
                    remote_port,
                } => {
                    run_ssh_tunnel_collector(
                        task_node_id,
                        SshTunnelTarget {
                            user,
                            host,
                            ssh_port,
                            ssh_key,
                            remote_port,
                        },
                        store,
                        tx,
                    )
                    .await
                }
            }
        });
        self.tasks.insert(node_id, handle);
    }

    pub async fn remove_node(&mut self, node_id: &str) -> bool {
        if let Some(handle) = self.tasks.remove(node_id) {
            handle.abort();
        }
        self.store.write().await.remove_node(node_id)
    }

    pub fn shutdown_all(&mut self) {
        for (_, h) in self.tasks.drain() {
            h.abort();
        }
    }
}

impl Drop for NodeManager {
    fn drop(&mut self) {
        self.shutdown_all();
    }
}

async fn run_local_collector(
    node_id: String,
    store: Arc<RwLock<HubStore>>,
    tx: broadcast::Sender<HubEvent>,
) {
    let mut sampler = ProbeSampler::new(node_id.clone(), None, Vec::new());
    let topo = sampler.topology().clone();
    if let Some(snap) = store.write().await.set_node_topology(&node_id, topo) {
        let _ = tx.send(HubEvent::NodeStatus {
            node: Box::new(snap),
        });
    }

    let mut ticker = tokio::time::interval(Duration::from_millis(200));
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    loop {
        ticker.tick().await;
        let frame = sampler.sample_frame();
        let alerts = store.write().await.ingest_frame(frame.clone());
        let _ = tx.send(HubEvent::Telemetry {
            frame: Box::new(frame),
        });
        for alert in alerts {
            let _ = tx.send(HubEvent::Alert { alert });
        }
    }
}

async fn run_ws_collector(
    node_id: String,
    url: String,
    store: Arc<RwLock<HubStore>>,
    tx: broadcast::Sender<HubEvent>,
) {
    loop {
        match connect_async(&url).await {
            Ok((ws, _)) => {
                tracing::info!(node = %node_id, url = %url, "connected to probe");
                if let Some(snap) = store.write().await.set_node_connection(&node_id, true, None) {
                    let _ = tx.send(HubEvent::NodeStatus {
            node: Box::new(snap),
        });
                }
                let (_, mut read) = ws.split();
                while let Some(msg) = read.next().await {
                    match msg {
                        Ok(tokio_tungstenite::tungstenite::Message::Text(text)) => {
                            if let Ok(pm) = serde_json::from_str::<ProbeMessage>(&text) {
                                handle_probe_message(&node_id, pm, &store, &tx).await;
                            }
                        }
                        Ok(tokio_tungstenite::tungstenite::Message::Close(_)) => break,
                        Err(e) => {
                            tracing::warn!(node = %node_id, error = %e, "probe ws read error");
                            break;
                        }
                        _ => {}
                    }
                }
                if let Some(snap) = store.write().await.set_node_connection(
                    &node_id,
                    false,
                    Some("probe disconnected".to_string()),
                ) {
                    let _ = tx.send(HubEvent::NodeStatus {
            node: Box::new(snap),
        });
                }
            }
            Err(e) => {
                if let Some(snap) = store.write().await.set_node_connection(
                    &node_id,
                    false,
                    Some(format!("connect failed: {e}")),
                ) {
                    let _ = tx.send(HubEvent::NodeStatus {
            node: Box::new(snap),
        });
                }
            }
        }
        tokio::time::sleep(Duration::from_secs(2)).await;
    }
}

/// Builds the `ssh` CLI argument list for a managed local-to-remote probe port forward.
pub fn build_ssh_tunnel_args(
    user: &str,
    host: &str,
    ssh_port: Option<u16>,
    ssh_key: Option<&str>,
    local_port: u16,
    remote_port: u16,
) -> Vec<String> {
    let mut args: Vec<String> = [
        "-N",
        "-o",
        "BatchMode=yes",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "ServerAliveInterval=10",
        "-o",
        "ServerAliveCountMax=3",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    if let Some(port) = ssh_port
        && port > 0
    {
        args.push("-p".to_string());
        args.push(port.to_string());
    }
    if let Some(key) = ssh_key
        && !key.is_empty()
    {
        args.push("-i".to_string());
        args.push(key.to_string());
    }
    args.push("-L".to_string());
    args.push(format!("127.0.0.1:{local_port}:127.0.0.1:{remote_port}"));
    args.push(format!("{user}@{host}"));
    args
}

struct SshTunnelTarget {
    user: String,
    host: String,
    ssh_port: Option<u16>,
    ssh_key: Option<String>,
    remote_port: u16,
}

async fn run_ssh_tunnel_collector(
    node_id: String,
    target: SshTunnelTarget,
    store: Arc<RwLock<HubStore>>,
    tx: broadcast::Sender<HubEvent>,
) {
    let SshTunnelTarget {
        user,
        host,
        ssh_port,
        ssh_key,
        remote_port,
    } = target;
    loop {
        let local_port = match pick_ephemeral_port() {
            Some(p) => p,
            None => {
                tokio::time::sleep(Duration::from_secs(2)).await;
                continue;
            }
        };

        let args = build_ssh_tunnel_args(
            &user,
            &host,
            ssh_port,
            ssh_key.as_deref(),
            local_port,
            remote_port,
        );
        let mut cmd = Command::new("ssh");
        cmd.args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                if let Some(snap) = store.write().await.set_node_connection(
                    &node_id,
                    false,
                    Some(format!("ssh spawn failed: {e}")),
                ) {
                    let _ = tx.send(HubEvent::NodeStatus {
            node: Box::new(snap),
        });
                }
                tokio::time::sleep(Duration::from_secs(3)).await;
                continue;
            }
        };

        let ws_url = format!("ws://127.0.0.1:{local_port}/ws");
        // Wait up to 4 seconds for SSH port-forward to come up
        let mut connected_ws = None;
        for _ in 0..20 {
            if let Ok(Some(status)) = child.try_wait() {
                if let Some(snap) = store.write().await.set_node_connection(
                    &node_id,
                    false,
                    Some(format!("ssh tunnel exited ({status})")),
                ) {
                    let _ = tx.send(HubEvent::NodeStatus {
            node: Box::new(snap),
        });
                }
                break;
            }
            if let Ok((ws, _)) = connect_async(&ws_url).await {
                connected_ws = Some(ws);
                break;
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }

        if let Some(ws) = connected_ws {
            tracing::info!(node = %node_id, host = %host, local_port, "connected via SSH tunnel");
            if let Some(snap) = store.write().await.set_node_connection(&node_id, true, None) {
                let _ = tx.send(HubEvent::NodeStatus {
            node: Box::new(snap),
        });
            }
            let (_, mut read) = ws.split();
            while let Some(msg) = read.next().await {
                match msg {
                    Ok(tokio_tungstenite::tungstenite::Message::Text(text)) => {
                        if let Ok(pm) = serde_json::from_str::<ProbeMessage>(&text) {
                            handle_probe_message(&node_id, pm, &store, &tx).await;
                        }
                    }
                    Ok(tokio_tungstenite::tungstenite::Message::Close(_)) => break,
                    Err(_) => break,
                    _ => {}
                }
            }
            if let Some(snap) = store.write().await.set_node_connection(
                &node_id,
                false,
                Some("SSH tunnel stream closed".to_string()),
            ) {
                let _ = tx.send(HubEvent::NodeStatus {
            node: Box::new(snap),
        });
            }
        }

        let _ = child.kill().await;
        tokio::time::sleep(Duration::from_secs(2)).await;
    }
}

async fn handle_probe_message(
    node_id: &str,
    pm: ProbeMessage,
    store: &Arc<RwLock<HubStore>>,
    tx: &broadcast::Sender<HubEvent>,
) {
    match pm {
        ProbeMessage::Handshake { mut topology } => {
            topology.node_id = node_id.to_string();
            if let Some(snap) = store.write().await.set_node_topology(node_id, topology) {
                let _ = tx.send(HubEvent::NodeStatus {
            node: Box::new(snap),
        });
            }
        }
        ProbeMessage::Telemetry { mut frame } => {
            frame.node_id = node_id.to_string();
            let alerts = store.write().await.ingest_frame((*frame).clone());
            let _ = tx.send(HubEvent::Telemetry { frame });
            for alert in alerts {
                let _ = tx.send(HubEvent::Alert { alert });
            }
        }
        ProbeMessage::Log { mut entry } => {
            entry.node_id = node_id.to_string();
            let (stored, alert) = store.write().await.ingest_log(entry);
            let _ = tx.send(HubEvent::Log { entry: stored });
            if let Some(alert) = alert {
                let _ = tx.send(HubEvent::Alert { alert });
            }
        }
    }
}

fn pick_ephemeral_port() -> Option<u16> {
    let listener = TcpListener::bind("127.0.0.1:0").ok()?;
    Some(listener.local_addr().ok()?.port())
}
