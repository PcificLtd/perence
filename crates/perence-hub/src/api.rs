use crate::collector::NodeManager;
use crate::store::HubStore;
use crate::types::{BenchmarkRun, HubEvent, NodeSnapshot, NodeSpec, RunComparison, RunReplay};
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use chrono::Utc;
use futures_util::{SinkExt, StreamExt};
use perence_probe::logs::parse_log_line;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::{Mutex, RwLock, broadcast};
use tower_http::cors::CorsLayer;
use tower_http::services::{ServeDir, ServeFile};

#[derive(Clone)]
pub struct HubState {
    pub store: Arc<RwLock<HubStore>>,
    pub nodes: Arc<Mutex<NodeManager>>,
    pub tx: broadcast::Sender<HubEvent>,
}

pub fn build_hub_router(state: HubState, ui_dir: Option<PathBuf>) -> Router {
    let api = Router::new()
        .route("/ws/live", get(ws_live_handler))
        .route("/api/health", get(health_handler))
        .route("/api/discover", get(discover_handler))
        .route("/api/nodes", get(list_nodes_handler).post(add_node_handler))
        .route("/api/nodes/{id}", delete(delete_node_handler))
        .route("/api/nodes/{id}/snapshot", get(node_snapshot_handler))
        .route("/api/runs", get(list_runs_handler).post(start_run_handler))
        .route("/api/runs/compare", get(compare_runs_handler))
        .route("/api/runs/{id}", get(get_run_handler))
        .route("/api/runs/{id}/replay", get(replay_run_handler))
        .route("/api/runs/{id}/phase", post(add_phase_handler))
        .route("/api/runs/{id}/log", post(add_run_log_handler))
        .route("/api/runs/{id}/complete", post(complete_run_handler))
        .layer(CorsLayer::permissive())
        .with_state(state);

    if let Some(dir) = ui_dir
        && dir.exists()
    {
        let index = dir.join("index.html");
        api.fallback_service(ServeDir::new(dir).not_found_service(ServeFile::new(index)))
    } else {
        api
    }
}

async fn health_handler() -> Json<serde_json::Value> {
    Json(serde_json::json!({ "status": "ok", "service": "perence-hub" }))
}

async fn discover_handler(State(state): State<HubState>) -> Json<serde_json::Value> {
    let store = state.store.read().await;
    let nodes = store.list_nodes();
    let default_node = nodes
        .iter()
        .find(|n| {
            n.connected
                && n.topology
                    .as_ref()
                    .is_some_and(|t| t.vendor.eq_ignore_ascii_case("NVIDIA"))
        })
        .or_else(|| nodes.iter().find(|n| n.connected))
        .or_else(|| nodes.first())
        .map(|n| n.id.clone());
    let active_runs: Vec<serde_json::Value> = store
        .list_runs()
        .into_iter()
        .filter(|r| r.status == "running")
        .map(|r| {
            serde_json::json!({
                "id": r.id,
                "name": r.name,
                "engine": r.engine,
                "node_id": r.node_id,
            })
        })
        .collect();
    let node_summaries: Vec<serde_json::Value> = nodes
        .iter()
        .map(|n| {
            serde_json::json!({
                "id": n.id,
                "connected": n.connected,
                "chip": n.topology.as_ref().map(|t| t.chip_name.clone()),
                "sm_count": n.topology.as_ref().map(|t| t.sm_count),
            })
        })
        .collect();
    let default_id_str = default_node.as_deref().unwrap_or("auto");
    Json(serde_json::json!({
        "service": "perence-hub",
        "default_node_id": default_node,
        "shm_path": "/dev/shm/perence_telemetry.shm",
        "nodes": node_summaries,
        "active_runs": active_runs,
        "run_template": format!(
            "perence-hub bench --name <run-name> --engine <perence|basalt> --node {default_id_str} -- <benchmark-command>"
        ),
    }))
}

async fn list_nodes_handler(State(state): State<HubState>) -> Json<Vec<NodeSnapshot>> {
    Json(state.store.read().await.list_nodes())
}

async fn add_node_handler(
    State(state): State<HubState>,
    Json(spec): Json<NodeSpec>,
) -> (StatusCode, Json<NodeSnapshot>) {
    let id = spec.id.clone();
    state.nodes.lock().await.add_node(spec).await;
    let snap = state
        .store
        .read()
        .await
        .get_node_snapshot(&id)
        .expect("node just inserted");
    (StatusCode::CREATED, Json(snap))
}

async fn delete_node_handler(
    State(state): State<HubState>,
    Path(id): Path<String>,
) -> StatusCode {
    if state.nodes.lock().await.remove_node(&id).await {
        StatusCode::NO_CONTENT
    } else {
        StatusCode::NOT_FOUND
    }
}

async fn node_snapshot_handler(
    State(state): State<HubState>,
    Path(id): Path<String>,
) -> Result<Json<NodeSnapshot>, StatusCode> {
    state
        .store
        .read()
        .await
        .get_node_snapshot(&id)
        .map(Json)
        .ok_or(StatusCode::NOT_FOUND)
}

#[derive(Deserialize)]
struct StartRunReq {
    name: String,
    #[serde(default = "default_engine")]
    engine: String,
    #[serde(default = "default_model")]
    model: String,
    node_id: String,
    #[serde(default)]
    tags: Vec<String>,
}

fn default_engine() -> String {
    "perence".to_string()
}

fn default_model() -> String {
    "unknown".to_string()
}

async fn start_run_handler(
    State(state): State<HubState>,
    Json(req): Json<StartRunReq>,
) -> (StatusCode, Json<BenchmarkRun>) {
    let run = state
        .store
        .write()
        .await
        .start_run(req.name, req.engine, req.model, req.node_id, req.tags);
    let _ = state.tx.send(HubEvent::RunUpdate { run: run.clone() });
    (StatusCode::CREATED, Json(run))
}

async fn list_runs_handler(State(state): State<HubState>) -> Json<Vec<BenchmarkRun>> {
    Json(state.store.read().await.list_runs())
}

async fn get_run_handler(
    State(state): State<HubState>,
    Path(id): Path<String>,
) -> Result<Json<BenchmarkRun>, StatusCode> {
    state
        .store
        .read()
        .await
        .get_run(&id)
        .map(Json)
        .ok_or(StatusCode::NOT_FOUND)
}

async fn replay_run_handler(
    State(state): State<HubState>,
    Path(id): Path<String>,
) -> Result<Json<RunReplay>, (StatusCode, String)> {
    state
        .store
        .read()
        .await
        .load_replay(&id)
        .map(Json)
        .map_err(|e| (StatusCode::NOT_FOUND, e.to_string()))
}

#[derive(Deserialize)]
struct CompareQuery {
    a: String,
    b: String,
}

async fn compare_runs_handler(
    State(state): State<HubState>,
    Query(q): Query<CompareQuery>,
) -> Result<Json<RunComparison>, (StatusCode, String)> {
    state
        .store
        .read()
        .await
        .compare_runs(&q.a, &q.b)
        .map(Json)
        .map_err(|e| (StatusCode::NOT_FOUND, e.to_string()))
}

#[derive(Deserialize)]
struct PhaseReq {
    name: String,
    note: Option<String>,
}

async fn add_phase_handler(
    State(state): State<HubState>,
    Path(id): Path<String>,
    Json(req): Json<PhaseReq>,
) -> Result<Json<BenchmarkRun>, (StatusCode, String)> {
    let run = state
        .store
        .write()
        .await
        .add_phase(&id, req.name, req.note)
        .map_err(|e| (StatusCode::NOT_FOUND, e.to_string()))?;
    let _ = state.tx.send(HubEvent::RunUpdate { run: run.clone() });
    Ok(Json(run))
}

#[derive(Deserialize)]
struct RunLogReq {
    line: String,
    #[serde(default = "default_bench_source")]
    source: String,
    level: Option<String>,
    node_id: Option<String>,
}

fn default_bench_source() -> String {
    "benchmark".to_string()
}

async fn add_run_log_handler(
    State(state): State<HubState>,
    Path(id): Path<String>,
    Json(req): Json<RunLogReq>,
) -> Result<StatusCode, (StatusCode, String)> {
    let node_id = {
        let store = state.store.read().await;
        req.node_id.unwrap_or_else(|| {
            store
                .get_run(&id)
                .map(|r| r.node_id)
                .unwrap_or_else(|| "unknown".to_string())
        })
    };
    let mut entry = parse_log_line(0, &node_id, &req.source, Utc::now().timestamp_millis(), &req.line);
    if let Some(lvl) = req.level {
        entry.level = lvl.to_ascii_uppercase();
    }

    let (stored_entry, alert) = state
        .store
        .write()
        .await
        .append_run_log(&id, entry)
        .map_err(|e| (StatusCode::NOT_FOUND, e.to_string()))?;

    let _ = state.tx.send(HubEvent::Log { entry: stored_entry });
    if let Some(alert) = alert {
        let _ = state.tx.send(HubEvent::Alert { alert });
    }
    Ok(StatusCode::ACCEPTED)
}

#[derive(Deserialize)]
struct CompleteRunReq {
    #[serde(default = "default_completed")]
    status: String,
    #[serde(default)]
    metrics: BTreeMap<String, f64>,
    notes: Option<String>,
}

fn default_completed() -> String {
    "completed".to_string()
}

async fn complete_run_handler(
    State(state): State<HubState>,
    Path(id): Path<String>,
    Json(req): Json<CompleteRunReq>,
) -> Result<Json<BenchmarkRun>, (StatusCode, String)> {
    let run = state
        .store
        .write()
        .await
        .complete_run(&id, req.status, req.metrics, req.notes)
        .map_err(|e| (StatusCode::NOT_FOUND, e.to_string()))?;
    let _ = state.tx.send(HubEvent::RunUpdate { run: run.clone() });
    Ok(Json(run))
}

async fn ws_live_handler(ws: WebSocketUpgrade, State(state): State<HubState>) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_live_ws(socket, state))
}

async fn handle_live_ws(socket: WebSocket, state: HubState) {
    let (mut sender, mut receiver) = socket.split();

    // Subscribe BEFORE taking the bootstrap snapshot so RunUpdate / Log / Alert
    // events emitted while capturing or sending Bootstrap can never be lost.
    let mut rx = state.tx.subscribe();
    let (bootstrap, max_boot_log_id, max_boot_alert_id) = {
        let store = state.store.read().await;
        let logs = store.recent_logs(600);
        let alerts = store.recent_alerts(200);
        let max_log_id = logs.iter().map(|l| l.id).max().unwrap_or(0);
        let max_alert_id = alerts.iter().map(|a| a.id).max().unwrap_or(0);
        let evt = HubEvent::Bootstrap {
            nodes: store.list_nodes(),
            history: store.history_by_node(600),
            logs,
            alerts,
            runs: store.list_runs(),
        };
        (evt, max_log_id, max_alert_id)
    };
    if let Ok(json) = serde_json::to_string(&bootstrap)
        && sender.send(Message::Text(json.into())).await.is_err()
    {
        return;
    }

    let send_task = tokio::spawn(async move {
        loop {
            match rx.recv().await {
                Ok(evt) => {
                    let already_in_bootstrap = match &evt {
                        HubEvent::Log { entry } => entry.id <= max_boot_log_id,
                        HubEvent::Alert { alert } => alert.id <= max_boot_alert_id,
                        _ => false,
                    };
                    if already_in_bootstrap {
                        continue;
                    }
                    if let Ok(json) = serde_json::to_string(&evt)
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
