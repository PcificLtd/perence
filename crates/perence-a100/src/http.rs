use crate::weights::Format;
use std::time::Duration;

use qwen4_server::{
    json_grammar::JsonGrammarState, qwen4_chat::ThinkingBudget, qwen4_sampler::SamplingParams,
};
use tokio::sync::{mpsc, watch};
use zeroize::Zeroize;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Generate,
    Prewarm,
    Delete,
}

pub struct Job {
    pub action: Action,
    pub tokens: Vec<i32>,
    pub sampling: SamplingParams,
    pub max_tokens: usize,
    pub grammar: Option<JsonGrammarState>,
    pub scope: Option<String>,
    pub ttl: Option<Duration>,
    pub cache_write: bool,
    pub thinking: Option<ThinkingBudget>,
    pub thinking_open: bool,
    pub images: Vec<crate::resize::Frame>,
    pub visual: Option<[u8; 32]>,
    pub response: Replies,
}

impl Job {
    pub fn clear_images(&mut self) {
        self.images.clear();
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        self.tokens.zeroize();
        self.clear_images();
        self.scope.zeroize();
        self.visual.zeroize();
        self.sampling.logit_bias.zeroize();
        self.sampling.seed.zeroize();
    }
}

#[derive(Debug)]
pub enum Event {
    Cached(usize),
    Token(i32),
    Stats {
        drafted: usize,
        checked: usize,
        accepted: usize,
    },
    Done {
        reason: String,
        cached_tokens: usize,
    },
    Error(String),
}

#[derive(Clone)]
pub struct Replies {
    tx: mpsc::Sender<Event>,
    stalled: watch::Sender<bool>,
}

struct Inbox {
    rx: mpsc::Receiver<Event>,
    stalled: watch::Receiver<bool>,
}

fn responses() -> (Replies, Inbox) {
    let (tx, rx) = mpsc::channel(1024);
    let (stalled, signal) = watch::channel(false);
    (
        Replies { tx, stalled },
        Inbox {
            rx,
            stalled: signal,
        },
    )
}

impl Replies {
    pub fn send(&self, event: Event) -> Result<(), mpsc::error::TrySendError<Event>> {
        use mpsc::error::TrySendError;
        if *self.stalled.borrow() {
            return Err(TrySendError::Closed(event));
        }
        self.tx.try_send(event).inspect_err(|e| {
            if matches!(e, TrySendError::Full(_)) {
                self.stalled.send_replace(true);
            }
        })
    }

    pub fn is_closed(&self) -> bool {
        self.tx.is_closed() || *self.stalled.borrow()
    }

    pub async fn closed(&self) {
        let mut signal = self.stalled.subscribe();
        tokio::select! {
            _ = self.tx.closed() => {},
            _ = signal.wait_for(|stalled| *stalled) => {}
        }
    }
}

impl Inbox {
    async fn recv(&mut self) -> Option<Event> {
        let event = self.rx.recv().await;
        if *self.stalled.borrow() {
            self.rx.close();
            return Some(Event::Error("response reader fell behind".into()));
        }
        event
    }

    fn close(&mut self) {
        self.rx.close();
    }
}

mod output;
mod realtime;
mod request;

use axum::serve::ListenerExt;
use axum::{
    Json, Router,
    body::Bytes,
    extract::{DefaultBodyLimit, Path, State},
    http::{HeaderMap, HeaderValue, StatusCode, header::CACHE_CONTROL},
    response::{IntoResponse, Response},
    routing::{delete, get, post},
};
use qwen4_server::qwen4_tokenizer::Qwen4Tokenizer;
use serde_json::json;
use std::sync::Arc;
use tokio::net::TcpListener;

use request::Server;

impl Format {
    pub fn model_id(self) -> &'static str {
        match self {
            Self::Int8 => "Qwen4-35B-A3B-INT8",
            Self::Fp8 => "Qwen4-35B-A3B-FP8",
        }
    }
}

pub async fn serve_with_limits(
    listener: TcpListener,
    tok: Arc<Qwen4Tokenizer>,
    tx: mpsc::Sender<Job>,
    max_seq_len: usize,
    max_concurrent_slots: usize,
    format: Format,
) -> anyhow::Result<()> {
    let bind = listener.local_addr()?.ip();
    let listener = listener.tap_io(|stream| {
        let _ = stream.set_nodelay(true);
    });
    axum::serve(
        listener,
        router_for(tok, tx, max_seq_len, max_concurrent_slots, bind, format),
    )
    .await?;
    Ok(())
}

pub fn router(
    tok: Arc<Qwen4Tokenizer>,
    tx: mpsc::Sender<Job>,
    max_seq_len: usize,
    max_concurrent_slots: usize,
    bind: std::net::IpAddr,
) -> Router {
    router_for(
        tok,
        tx,
        max_seq_len,
        max_concurrent_slots,
        bind,
        Format::Int8,
    )
}

pub fn router_for(
    tok: Arc<Qwen4Tokenizer>,
    tx: mpsc::Sender<Job>,
    max_seq_len: usize,
    max_concurrent_slots: usize,
    bind: std::net::IpAddr,
    format: Format,
) -> Router {
    let server = Arc::new(Server {
        model: format.model_id(),
        tok,
        tx,
        max_seq_len,
        max_concurrent_slots,
        local_cache: bind.is_loopback(),
        fence: Default::default(),
        masks: Default::default(),
    });
    Router::new()
        .route("/health",get(health))
        .route("/ping",get(health))
        .route("/v1/models",get(async|State(s):State<Arc<Server>>|Json(json!({"object":"list","data":[{"id":s.model,"object":"model","owned_by":"perence"}]}))))
        .route("/v1/chat/completions",post(chat))
        .route("/v1/realtime",get(realtime::upgrade))
        .route("/v1/ws",get(realtime::upgrade))
        .route("/v1/prewarm",post(prewarm))
        .route("/v1/cache/run/{run}",delete(delete_run))
        .layer(DefaultBodyLimit::max(64<<20))
        .layer(axum::middleware::map_response(async |mut r:Response| {
            r.headers_mut().entry(CACHE_CONTROL).or_insert(HeaderValue::from_static("no-store"));
            r
        }))
        .with_state(server)
}

async fn health(State(s): State<Arc<Server>>) -> Response {
    if s.tx.is_closed() {
        return unavailable();
    }
    Json(json!({"status":"ok","model":s.model,"max_seq_len":s.max_seq_len,"max_concurrent_slots":s.max_concurrent_slots})).into_response()
}

fn fail(status: StatusCode, message: impl Into<String>) -> Response {
    let kind = if status.is_client_error() {
        "invalid_request_error"
    } else {
        "server_error"
    };
    (
        status,
        Json(json!({"error":{"message":message.into(),"type":kind}})),
    )
        .into_response()
}

fn unavailable() -> Response {
    fail(
        StatusCode::SERVICE_UNAVAILABLE,
        "inference worker unavailable",
    )
}

async fn chat(State(s): State<Arc<Server>>, headers: HeaderMap, body: Bytes) -> Response {
    dispatch(s, headers, body, Action::Generate).await
}

async fn prewarm(State(s): State<Arc<Server>>, headers: HeaderMap, body: Bytes) -> Response {
    dispatch(s, headers, body, Action::Prewarm).await
}

async fn dispatch(s: Arc<Server>, headers: HeaderMap, body: Bytes, action: Action) -> Response {
    let Ok(permit) = s.tx.reserve().await else {
        return unavailable();
    };
    let state = s.clone();
    let (prepared, mut output) = match tokio::task::spawn_blocking(move || {
        let result = state.prepare(&headers, &body, action);
        if let Ok(mut raw) = body.try_into_mut() {
            raw.as_mut().zeroize();
        }
        result
    })
    .await
    {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => return fail(StatusCode::BAD_REQUEST, e),
        Err(_) => {
            return fail(
                StatusCode::INTERNAL_SERVER_ERROR,
                "prompt preparation failed",
            );
        }
    };
    if action == Action::Prewarm && !prepared.job.cache_write {
        return fail(StatusCode::BAD_REQUEST, "prewarm requires cache writes");
    }
    s.submit(permit, prepared);
    let result = if action == Action::Prewarm {
        loop {
            match output.rx.recv().await {
                Some(Event::Done { cached_tokens, .. }) => {
                    break Ok(Json(json!({"cached_tokens":cached_tokens})).into_response());
                }
                Some(Event::Error(msg)) => break Err(msg),
                Some(_) => {}
                None => return unavailable(),
            }
        }
    } else if output.stream {
        output.sse().await
    } else {
        output.complete().await
    };
    result.unwrap_or_else(|e| fail(StatusCode::INTERNAL_SERVER_ERROR, e))
}

async fn delete_run(
    State(s): State<Arc<Server>>,
    Path(run): Path<String>,
    headers: HeaderMap,
) -> Response {
    let (tx, mut rx) = responses();
    let job = match s.delete_job(&headers, &run, tx) {
        Ok(job) => job,
        Err(e) => return fail(StatusCode::BAD_REQUEST, e),
    };
    if s.enqueue(job).await.is_err() {
        return unavailable();
    }
    match rx.recv().await {
        Some(Event::Done { .. }) => StatusCode::NO_CONTENT.into_response(),
        Some(Event::Error(msg)) => fail(StatusCode::INTERNAL_SERVER_ERROR, msg),
        _ => unavailable(),
    }
}
