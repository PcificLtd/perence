use crate::protocol::{NodeTopology, ProbeMessage, TelemetryFrame};
use crate::sampler::ProbeSampler;
use axum::extract::State;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::response::IntoResponse;
use axum::routing::get;
use axum::{Json, Router};
use futures_util::{SinkExt, StreamExt};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{RwLock, broadcast};

#[derive(Clone)]
pub struct ProbeState {
    pub topology: NodeTopology,
    pub latest: Arc<RwLock<Option<TelemetryFrame>>>,
    pub tx: broadcast::Sender<ProbeMessage>,
}

pub struct ProbeConfig {
    pub bind: SocketAddr,
    pub node_id: String,
    pub hz: f64,
    pub shm_path: Option<PathBuf>,
    pub log_files: Vec<PathBuf>,
}

pub fn build_probe_router(state: ProbeState) -> Router {
    Router::new()
        .route("/health", get(health_handler))
        .route("/topology", get(topology_handler))
        .route("/snapshot", get(snapshot_handler))
        .route("/ws", get(ws_handler))
        .with_state(state)
}

async fn health_handler() -> Json<serde_json::Value> {
    Json(serde_json::json!({ "status": "ok" }))
}

async fn topology_handler(State(state): State<ProbeState>) -> Json<NodeTopology> {
    Json(state.topology.clone())
}

async fn snapshot_handler(State(state): State<ProbeState>) -> Json<serde_json::Value> {
    let latest = state.latest.read().await.clone();
    Json(serde_json::json!({
        "topology": state.topology,
        "latest": latest,
    }))
}

async fn ws_handler(
    ws: WebSocketUpgrade,
    State(state): State<ProbeState>,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_ws(socket, state))
}

async fn handle_ws(socket: WebSocket, state: ProbeState) {
    let (mut sender, mut receiver) = socket.split();

    let handshake = ProbeMessage::Handshake {
        topology: state.topology.clone(),
    };
    if let Ok(json) = serde_json::to_string(&handshake)
        && sender.send(Message::Text(json.into())).await.is_err()
    {
        return;
    }

    if let Some(frame) = state.latest.read().await.clone()
        && let Ok(json) = serde_json::to_string(&ProbeMessage::Telemetry {
            frame: Box::new(frame),
        })
        && sender.send(Message::Text(json.into())).await.is_err()
    {
        return;
    }

    let mut rx = state.tx.subscribe();
    let send_task = tokio::spawn(async move {
        loop {
            match rx.recv().await {
                Ok(msg) => {
                    if let Ok(json) = serde_json::to_string(&msg)
                        && sender.send(Message::Text(json.into())).await.is_err()
                    {
                        break;
                    }
                }
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
                Err(broadcast::error::RecvError::Closed) => break,
            }
        }
    });

    while let Some(Ok(msg)) = receiver.next().await {
        if matches!(msg, Message::Close(_)) {
            break;
        }
    }
    send_task.abort();
}

pub async fn run_probe_server(cfg: ProbeConfig) -> anyhow::Result<()> {
    let hz = cfg.hz.clamp(1.0, 10.0);
    let interval_ms = (1000.0 / hz).round() as u64;

    let mut sampler = ProbeSampler::new(cfg.node_id, cfg.shm_path, cfg.log_files);
    let topology = sampler.topology().clone();
    let (tx, _) = broadcast::channel::<ProbeMessage>(32);
    let latest = Arc::new(RwLock::new(Some(sampler.sample_frame())));

    let state = ProbeState {
        topology,
        latest: latest.clone(),
        tx: tx.clone(),
    };

    let sampler_tx = tx.clone();
    let sampler_latest = latest.clone();
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(Duration::from_millis(interval_ms));
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            ticker.tick().await;
            let frame = sampler.sample_frame();
            *sampler_latest.write().await = Some(frame.clone());
            let _ = sampler_tx.send(ProbeMessage::Telemetry {
                frame: Box::new(frame),
            });

            for entry in sampler.poll_logs() {
                let _ = sampler_tx.send(ProbeMessage::Log { entry });
            }
        }
    });

    let app = build_probe_router(state);
    let listener = tokio::net::TcpListener::bind(cfg.bind).await?;
    tracing::info!(bind = %cfg.bind, hz = hz, "perence-probe listening");
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
}
