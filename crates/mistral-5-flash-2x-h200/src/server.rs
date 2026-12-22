use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail, ensure};
use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::Semaphore;
use zeroize::{Zeroize, Zeroizing};

use crate::contracts::{
    CacheTier, FinishReason, ImageInput, ProgressiveReadyState, ReasoningEffort, RequestPriority,
    RequestSpec, RunIdentity, TokenEvent, TokenUsage, VISION_PLACEHOLDER_TOKEN, extend_sensitive,
    push_sensitive, scrub_json, sha256_hex,
};
use crate::engine::{
    CacheDirectives, CancellationToken, HealthSnapshot, QueueFull, SharedEngine,
    parse_cache_policy, split_tool_call_id,
};
use crate::model_config::{MODEL_ID, PAGE_TOKENS};
use crate::tokenizer::Tokenizer;
use crate::ws;

pub use crate::contracts::AUTHENTICATED_TENANT_HEADER;

const MAX_CONNECTIONS: usize = 512;
const HEADER_READ_TIMEOUT: Duration = Duration::from_secs(30);
const BODY_READ_TIMEOUT: Duration = Duration::from_secs(120);
const SSE_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(15);

#[derive(Clone, Default)]
pub struct AuthConfig {
    api_key: Option<String>,
    allow_unauthenticated_dev: bool,
}

impl std::fmt::Debug for AuthConfig {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AuthConfig")
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("allow_unauthenticated_dev", &self.allow_unauthenticated_dev)
            .finish()
    }
}

impl AuthConfig {
    pub fn new(api_key: Option<String>, allow_unauthenticated_dev: bool) -> Self {
        Self {
            api_key,
            allow_unauthenticated_dev,
        }
    }

    pub fn validate_for_host(&self, host: &str) -> Result<()> {
        ensure!(
            !self.api_key.as_deref().is_some_and(str::is_empty),
            "API key cannot be empty"
        );
        ensure!(
            self.api_key.is_some() || self.allow_unauthenticated_dev || loopback_host(host),
            "non-loopback serving requires --api-key or --allow-unauthenticated-dev"
        );
        Ok(())
    }

    pub fn authenticate(&self, headers: &[(String, String)]) -> Result<AuthIdentity> {
        let Some(expected) = self.api_key.as_deref() else {
            return Ok(AuthIdentity { tenant: None });
        };
        ensure!(!expected.is_empty(), "API key cannot be empty");
        let mut values = headers
            .iter()
            .filter(|(name, _)| name.eq_ignore_ascii_case("authorization"))
            .map(|(_, value)| value.as_str());
        let value = values
            .next()
            .context("missing Authorization bearer token")?;
        ensure!(values.next().is_none(), "multiple Authorization headers");
        let token = value
            .strip_prefix("Bearer ")
            .filter(|token| !token.is_empty() && token.trim() == *token)
            .context("invalid Authorization bearer token")?;
        ensure!(
            bool::from(subtle::ConstantTimeEq::ct_eq(
                token.as_bytes(),
                expected.as_bytes()
            )),
            "invalid bearer token"
        );
        let digest = sha256_hex(expected.as_bytes());
        Ok(AuthIdentity {
            tenant: Some(format!("key-{}", &digest[..16])),
        })
    }
}

#[derive(Debug, Clone)]
pub struct AuthIdentity {
    tenant: Option<String>,
}

impl AuthIdentity {
    pub fn tenant(&self) -> Option<&str> {
        self.tenant.as_deref()
    }

    pub fn apply(&self, headers: &mut Vec<(String, String)>) -> Result<()> {
        headers.retain(|(name, _)| !name.eq_ignore_ascii_case(AUTHENTICATED_TENANT_HEADER));
        let Some(tenant) = self.tenant() else {
            return Ok(());
        };
        for (name, value) in headers.iter() {
            ensure!(
                !(name.eq_ignore_ascii_case("x-tenant-id")
                    || name.eq_ignore_ascii_case("x-perence-tenant-id"))
                    || value == tenant,
                "caller tenant does not match authenticated identity"
            );
        }
        headers.push((AUTHENTICATED_TENANT_HEADER.into(), tenant.into()));
        Ok(())
    }
}

fn loopback_host(host: &str) -> bool {
    let host = host.trim();
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    let host = host
        .strip_prefix('[')
        .and_then(|host| host.strip_suffix(']'))
        .unwrap_or(host);
    host.parse::<std::net::IpAddr>()
        .map(|address| address.is_loopback())
        .unwrap_or(false)
}

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub model_id: String,
    pub default_cache_tier: CacheTier,
    pub max_header_bytes: usize,
    pub max_body_bytes: usize,
    pub ws_queue: usize,
    pub auth: AuthConfig,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".into(),
            port: 8_000,
            model_id: MODEL_ID.into(),
            default_cache_tier: CacheTier::Standard,
            max_header_bytes: 64 * 1024,
            max_body_bytes: 64 * 1024 * 1024,
            ws_queue: 64,
            auth: AuthConfig::default(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub version: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Drop for HttpRequest {
    fn drop(&mut self) {
        self.body.zeroize();
        self.method.zeroize();
        self.path.zeroize();
        self.version.zeroize();
        for (name, value) in &mut self.headers {
            name.zeroize();
            value.zeroize();
        }
    }
}

#[derive(Debug)]
struct HttpError {
    status: u16,
    message: String,
}

impl HttpError {
    fn new(status: u16, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }
}

pub struct Server {
    listener: TcpListener,
    engine: SharedEngine,
    config: ServerConfig,
    tokenizer: Arc<Tokenizer>,
    next_request: Arc<AtomicU64>,
    connections: Arc<Semaphore>,
}

impl Server {
    pub async fn bind(config: ServerConfig, engine: SharedEngine) -> Result<Self> {
        Self::bind_with_tokenizer(config, engine, Arc::new(Tokenizer::byte_fallback())).await
    }

    pub async fn bind_with_tokenizer(
        config: ServerConfig,
        engine: SharedEngine,
        tokenizer: Arc<Tokenizer>,
    ) -> Result<Self> {
        config.auth.validate_for_host(&config.host)?;
        let listener = TcpListener::bind((config.host.as_str(), config.port)).await?;
        engine.set_tokenizer(tokenizer.clone())?;
        Ok(Self {
            listener,
            engine,
            config,
            tokenizer,
            next_request: Arc::new(AtomicU64::new(1)),
            connections: Arc::new(Semaphore::new(MAX_CONNECTIONS)),
        })
    }

    pub fn local_addr(&self) -> Result<std::net::SocketAddr> {
        Ok(self.listener.local_addr()?)
    }

    pub async fn run(self) -> Result<()> {
        let mut expiry = tokio::time::interval(Duration::from_secs(1));
        expiry.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            let (mut stream, address) = tokio::select! {
                _ = expiry.tick() => {
                    let engine = self.engine.clone();
                    drop(tokio::task::spawn_blocking(move || {
                        if let Err(error) = engine.purge_expired() {
                            tracing::warn!(%error, "cache expiry failed");
                        }
                    }));
                    continue;
                }
                accepted = self.listener.accept() => accepted?,
            };
            let Ok(permit) = Arc::clone(&self.connections).try_acquire_owned() else {
                let _ = write_json(
                    &mut stream,
                    429,
                    &json!({"error": "server connection limit reached"}),
                )
                .await;
                continue;
            };
            stream.set_nodelay(true)?;
            let engine = self.engine.clone();
            let config = self.config.clone();
            let tokenizer = Arc::clone(&self.tokenizer);
            let next_request = Arc::clone(&self.next_request);
            drop(tokio::spawn(async move {
                let _permit = permit;
                if let Err(error) =
                    handle_connection(stream, engine, config, tokenizer, next_request).await
                {
                    tracing::debug!(error_kind = error_kind(&error), %address, "connection closed with error");
                }
            }));
        }
    }
}

async fn handle_connection(
    mut stream: TcpStream,
    engine: SharedEngine,
    config: ServerConfig,
    tokenizer: Arc<Tokenizer>,
    next_request: Arc<AtomicU64>,
) -> Result<()> {
    let mut leftover = Zeroizing::new(Vec::<u8>::new());
    loop {
        let mut request = match read_request(&mut stream, &config, &mut leftover).await {
            Ok(Some(request)) => request,
            Ok(None) => return Ok(()),
            Err(error) => {
                return write_json(&mut stream, error.status, &json!({"error": error.message}))
                    .await;
            }
        };
        let keep_alive = wants_keep_alive(&request);
        let path = request.path.split('?').next().unwrap_or(&request.path);
        if path == "/v1/ws" || path == "/v1/realtime" {
            if !header(&request.headers, "upgrade")
                .is_some_and(|value| value.eq_ignore_ascii_case("websocket"))
            {
                return write_json(
                    &mut stream,
                    400,
                    &json!({"error": "missing Upgrade: websocket"}),
                )
                .await;
            }
            if request.method != "GET" {
                return write_json(&mut stream, 405, &json!({"error": "method not allowed"})).await;
            }
            if path == "/v1/realtime" {
                return ws::handle_realtime_connection(
                    stream,
                    request,
                    engine,
                    config.ws_queue,
                    config.default_cache_tier,
                    config.auth.clone(),
                    tokenizer,
                )
                .await;
            }
            return ws::handle_connection(
                stream,
                request,
                engine,
                config.ws_queue,
                config.default_cache_tier,
                config.auth.clone(),
                tokenizer,
            )
            .await;
        }
        let identity = match config.auth.authenticate(&request.headers) {
            Ok(identity) => identity,
            Err(error) => {
                write_json_conn(
                    &mut stream,
                    401,
                    &json!({"error": error.to_string()}),
                    false,
                    keep_alive,
                )
                .await?;
                if !keep_alive {
                    return Ok(());
                }
                continue;
            }
        };
        if let Err(error) = identity.apply(&mut request.headers) {
            write_json_conn(
                &mut stream,
                403,
                &json!({"error": error.to_string()}),
                false,
                keep_alive,
            )
            .await?;
            if !keep_alive {
                return Ok(());
            }
            continue;
        }
        match (request.method.as_str(), path) {
            ("GET", "/v1/models") => {
                let response = json!({
                    "object": "list",
                    "data": [{
                        "id": config.model_id,
                        "object": "model",
                        "created": 0,
                        "owned_by": "perence"
                    }]
                });
                write_json_conn(&mut stream, 200, &response, false, keep_alive).await?;
            }
            ("GET", "/v1/cache/stats") => match engine.cache_stats() {
                Ok(stats) => {
                    let mut response = serde_json::to_value(&stats)?;
                    response["meter"] = json!({
                        "hot": stats.hot_slots,
                        "warm": stats.warm_slots,
                        "cold": stats.cold_slots
                    });
                    write_json_conn(&mut stream, 200, &response, false, keep_alive).await?;
                }
                Err(error) => {
                    write_json_conn(
                        &mut stream,
                        500,
                        &json!({"error": error.to_string()}),
                        false,
                        keep_alive,
                    )
                    .await?;
                }
            },
            ("GET", "/health") => match engine.health() {
                Ok(health) => {
                    let mut response = serde_json::to_value(&health)?;
                    response["status"] = Value::String(
                        if health.ready_state.allows_text() {
                            "ok"
                        } else {
                            "loading"
                        }
                        .into(),
                    );
                    write_json_conn(&mut stream, 200, &response, false, keep_alive).await?;
                }
                Err(error) => {
                    write_json_conn(
                        &mut stream,
                        500,
                        &json!({"error": error.to_string()}),
                        false,
                        keep_alive,
                    )
                    .await?;
                }
            },
            ("GET", "/metrics") => match engine.health() {
                Ok(health) => {
                    write_plain(&mut stream, 200, &metrics_text(&health), keep_alive).await?;
                }
                Err(error) => {
                    write_json_conn(
                        &mut stream,
                        500,
                        &json!({"error": error.to_string()}),
                        false,
                        keep_alive,
                    )
                    .await?;
                }
            },
            ("GET", _) if cache_run_id_from_path(path).is_some() => {
                let run_engine = engine.clone();
                let mut req_clone = request.clone();
                request.body.zeroize();
                let res = tokio::task::spawn_blocking(move || get_run(&run_engine, &mut req_clone))
                    .await
                    .unwrap_or_else(|e| Err(anyhow::anyhow!("get_run failed: {e}")));
                match res {
                    Ok(response) => {
                        write_json_conn(&mut stream, 200, &response, false, keep_alive).await?;
                    }
                    Err(error) => {
                        let status = cache_error_status(&error);
                        write_json_conn(
                            &mut stream,
                            status,
                            &json!({"error": error.to_string()}),
                            false,
                            keep_alive,
                        )
                        .await?;
                    }
                }
            }
            ("DELETE", _) if cache_run_id_from_path(path).is_some() => {
                let run_engine = engine.clone();
                let mut req_clone = request.clone();
                request.body.zeroize();
                let res =
                    tokio::task::spawn_blocking(move || delete_run(&run_engine, &mut req_clone))
                        .await
                        .unwrap_or_else(|e| Err(anyhow::anyhow!("delete_run failed: {e}")));
                match res {
                    Ok(response) => {
                        write_json_conn(&mut stream, 200, &response, true, keep_alive).await?;
                    }
                    Err(error) => {
                        let status = cache_error_status(&error);
                        write_json_conn(
                            &mut stream,
                            status,
                            &json!({"error": error.to_string()}),
                            true,
                            keep_alive,
                        )
                        .await?;
                    }
                }
            }
            ("POST", "/v1/chat/completions") => {
                match handle_generation(
                    stream,
                    &mut leftover,
                    request,
                    GenCtx {
                        engine: engine.clone(),
                        config: config.clone(),
                        tokenizer: Arc::clone(&tokenizer),
                        next_request: Arc::clone(&next_request),
                    },
                    ResponseShape::Chat,
                    keep_alive,
                )
                .await?
                {
                    Some(returned) if keep_alive => stream = returned,
                    _ => return Ok(()),
                }
            }
            ("POST", "/v1/completions") => {
                match handle_generation(
                    stream,
                    &mut leftover,
                    request,
                    GenCtx {
                        engine: engine.clone(),
                        config: config.clone(),
                        tokenizer: Arc::clone(&tokenizer),
                        next_request: Arc::clone(&next_request),
                    },
                    ResponseShape::Completions,
                    keep_alive,
                )
                .await?
                {
                    Some(returned) if keep_alive => stream = returned,
                    _ => return Ok(()),
                }
            }
            ("POST", "/v1/responses") => {
                match handle_generation(
                    stream,
                    &mut leftover,
                    request,
                    GenCtx {
                        engine: engine.clone(),
                        config: config.clone(),
                        tokenizer: Arc::clone(&tokenizer),
                        next_request: Arc::clone(&next_request),
                    },
                    ResponseShape::Responses,
                    keep_alive,
                )
                .await?
                {
                    Some(returned) if keep_alive => stream = returned,
                    _ => return Ok(()),
                }
            }
            (
                _,
                "/v1/chat/completions"
                | "/v1/completions"
                | "/v1/responses"
                | "/v1/models"
                | "/v1/cache/stats"
                | "/health"
                | "/metrics"
                | "/v1/ws"
                | "/v1/realtime",
            ) => {
                write_json_conn(
                    &mut stream,
                    405,
                    &json!({"error": "method not allowed"}),
                    false,
                    keep_alive,
                )
                .await?;
            }
            _ => {
                write_json_conn(
                    &mut stream,
                    404,
                    &json!({"error": "not found"}),
                    false,
                    keep_alive,
                )
                .await?;
            }
        }
        if !keep_alive {
            return Ok(());
        }
    }
}

fn cache_run_id_from_path(path: &str) -> Option<&str> {
    path.strip_prefix("/v1/cache/runs/")
        .or_else(|| path.strip_prefix("/v1/cache/run/"))
        .filter(|id| !id.is_empty())
}

fn cache_error_status(error: &anyhow::Error) -> u16 {
    if error.downcast_ref::<TenantMismatch>().is_some() {
        return 403;
    }
    let message = error.to_string().to_ascii_lowercase();
    if message.contains("not live") || message.contains("not found") {
        404
    } else if message.contains("stale")
        || message.contains("conflict")
        || message.contains("deleted")
    {
        409
    } else {
        400
    }
}

fn wants_keep_alive(request: &HttpRequest) -> bool {
    if let Some(conn) = header(&request.headers, "connection") {
        if conn
            .split(',')
            .any(|tok| tok.trim().eq_ignore_ascii_case("close"))
        {
            return false;
        }
        if conn
            .split(',')
            .any(|tok| tok.trim().eq_ignore_ascii_case("keep-alive"))
        {
            return true;
        }
    }
    request.version == "HTTP/1.1"
}

async fn read_request(
    stream: &mut (impl tokio::io::AsyncRead + Unpin),
    config: &ServerConfig,
    leftover: &mut Zeroizing<Vec<u8>>,
) -> Result<Option<HttpRequest>, HttpError> {
    let mut data = Zeroizing::new(std::mem::take(&mut **leftover));
    let mut buffer = Zeroizing::new([0u8; 8_192]);
    let header_end = loop {
        if let Some(end) = find_bytes(&data, b"\r\n\r\n") {
            break end + 4;
        }
        if data.len() > config.max_header_bytes {
            return Err(HttpError::new(431, "HTTP headers too large"));
        }
        let read =
            match tokio::time::timeout(HEADER_READ_TIMEOUT, stream.read(&mut buffer[..])).await {
                Ok(Ok(read)) => read,
                Ok(Err(error)) => return Err(HttpError::new(400, error.to_string())),
                Err(_) => {
                    if data.is_empty() {
                        return Ok(None);
                    }
                    return Err(HttpError::new(408, "timed out reading HTTP headers"));
                }
            };
        if read == 0 {
            if data.is_empty() {
                return Ok(None);
            }
            return Err(HttpError::new(400, "connection closed before HTTP headers"));
        }
        extend_sensitive(&mut data, &buffer[..read]);
    };
    if header_end > config.max_header_bytes {
        return Err(HttpError::new(431, "HTTP headers too large"));
    }
    let head = std::str::from_utf8(&data[..header_end])
        .map_err(|error| HttpError::new(400, error.to_string()))?;
    let mut lines = head.split("\r\n");
    let request_line = lines
        .next()
        .ok_or_else(|| HttpError::new(400, "missing request line"))?;
    let mut parts = request_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| HttpError::new(400, "missing method"))?;
    let path = parts
        .next()
        .ok_or_else(|| HttpError::new(400, "missing path"))?;
    let version = parts
        .next()
        .ok_or_else(|| HttpError::new(400, "missing HTTP version"))?;
    if parts.next().is_some() {
        return Err(HttpError::new(400, "invalid HTTP request line"));
    }
    if version != "HTTP/1.1" && version != "HTTP/1.0" {
        return Err(HttpError::new(400, "unsupported HTTP version"));
    }
    let mut request = HttpRequest {
        method: method.into(),
        path: path.into(),
        version: version.into(),
        headers: Vec::new(),
        body: Vec::new(),
    };
    for line in lines.filter(|line| !line.is_empty()) {
        let (name, value) = line
            .split_once(':')
            .ok_or_else(|| HttpError::new(400, "invalid HTTP header"))?;
        if name.is_empty() || name.contains(' ') {
            return Err(HttpError::new(400, "invalid HTTP header name"));
        }
        request
            .headers
            .push((name.to_string(), value.trim().to_string()));
    }
    let chunked = request.headers.iter().any(|(name, value)| {
        name.eq_ignore_ascii_case("transfer-encoding")
            && value
                .split(',')
                .any(|token| token.trim().eq_ignore_ascii_case("chunked"))
    });
    request.body = if chunked {
        read_chunked_body(stream, &data[header_end..], config.max_body_bytes, leftover).await?
    } else {
        let content_length = match header(&request.headers, "content-length") {
            Some(value) => value
                .parse::<usize>()
                .map_err(|error| HttpError::new(400, error.to_string()))?,
            None => 0,
        };
        if content_length > config.max_body_bytes {
            return Err(HttpError::new(413, "HTTP body too large"));
        }
        while data.len() - header_end < content_length {
            let read =
                match tokio::time::timeout(BODY_READ_TIMEOUT, stream.read(&mut buffer[..])).await {
                    Ok(Ok(read)) => read,
                    Ok(Err(error)) => return Err(HttpError::new(400, error.to_string())),
                    Err(_) => return Err(HttpError::new(408, "timed out reading HTTP body")),
                };
            if read == 0 {
                return Err(HttpError::new(400, "connection closed during HTTP body"));
            }
            extend_sensitive(&mut data, &buffer[..read]);
        }
        let body = data[header_end..header_end + content_length].to_vec();
        if data.len() > header_end + content_length {
            extend_sensitive(leftover, &data[header_end + content_length..]);
        }
        body
    };
    data.zeroize();
    Ok(Some(request))
}

const MAX_CHUNK_LINE_BYTES: usize = 8 * 1024;
const MAX_TRAILER_BYTES: usize = 16 * 1024;

async fn read_chunked_body(
    stream: &mut (impl tokio::io::AsyncRead + Unpin),
    initial: &[u8],
    max_body_bytes: usize,
    leftover: &mut Zeroizing<Vec<u8>>,
) -> Result<Vec<u8>, HttpError> {
    let mut raw = Zeroizing::new(initial.to_vec());
    let mut decoded = Zeroizing::new(Vec::new());
    let mut buffer = Zeroizing::new([0u8; 8_192]);
    let mut cursor = 0usize;
    loop {
        let size_end = loop {
            let search_end = raw.len().min(cursor.saturating_add(MAX_CHUNK_LINE_BYTES));
            if let Some(pos) = find_bytes(&raw[cursor..search_end], b"\r\n") {
                break cursor + pos;
            }
            if raw.len().saturating_sub(cursor) >= MAX_CHUNK_LINE_BYTES {
                return Err(HttpError::new(400, "chunk size line too long"));
            }
            let read =
                match tokio::time::timeout(BODY_READ_TIMEOUT, stream.read(&mut buffer[..])).await {
                    Ok(Ok(read)) => read,
                    Ok(Err(error)) => return Err(HttpError::new(400, error.to_string())),
                    Err(_) => return Err(HttpError::new(408, "timed out reading chunked body")),
                };
            if read == 0 {
                return Err(HttpError::new(400, "unexpected EOF in chunked body"));
            }
            extend_sensitive(&mut raw, &buffer[..read]);
        };
        let size_line = std::str::from_utf8(&raw[cursor..size_end])
            .map_err(|_| HttpError::new(400, "invalid chunk size line"))?;
        let hex = size_line.split(';').next().unwrap_or("").trim();
        let chunk_len = usize::from_str_radix(hex, 16)
            .map_err(|_| HttpError::new(400, "invalid chunk hex size"))?;
        cursor = size_end + 2;
        if chunk_len == 0 {
            let mut trailer_bytes = 0usize;
            loop {
                let search_end = raw.len().min(cursor.saturating_add(MAX_CHUNK_LINE_BYTES));
                if let Some(pos) = find_bytes(&raw[cursor..search_end], b"\r\n") {
                    let line_len = pos + 2;
                    trailer_bytes = trailer_bytes.saturating_add(line_len);
                    if trailer_bytes > MAX_TRAILER_BYTES {
                        return Err(HttpError::new(431, "chunk trailer too large"));
                    }
                    cursor += line_len;
                    if pos == 0 {
                        break;
                    }
                    continue;
                }
                if raw.len().saturating_sub(cursor) >= MAX_CHUNK_LINE_BYTES {
                    return Err(HttpError::new(431, "chunk trailer line too long"));
                }
                let read =
                    match tokio::time::timeout(BODY_READ_TIMEOUT, stream.read(&mut buffer[..]))
                        .await
                    {
                        Ok(Ok(read)) => read,
                        Ok(Err(error)) => return Err(HttpError::new(400, error.to_string())),
                        Err(_) => {
                            return Err(HttpError::new(408, "timed out reading chunk trailer"));
                        }
                    };
                if read == 0 {
                    return Err(HttpError::new(400, "unexpected EOF in chunk trailer"));
                }
                extend_sensitive(&mut raw, &buffer[..read]);
            }
            if raw.len() > cursor {
                extend_sensitive(leftover, &raw[cursor..]);
            }
            return Ok(std::mem::take(&mut *decoded));
        }
        if decoded.len().saturating_add(chunk_len) > max_body_bytes {
            return Err(HttpError::new(413, "HTTP body too large"));
        }
        let need = cursor
            .checked_add(chunk_len)
            .and_then(|end| end.checked_add(2))
            .ok_or_else(|| HttpError::new(413, "chunked body overflow"))?;
        while raw.len() < need {
            let read =
                match tokio::time::timeout(BODY_READ_TIMEOUT, stream.read(&mut buffer[..])).await {
                    Ok(Ok(read)) => read,
                    Ok(Err(error)) => return Err(HttpError::new(400, error.to_string())),
                    Err(_) => return Err(HttpError::new(408, "timed out reading chunk data")),
                };
            if read == 0 {
                return Err(HttpError::new(400, "unexpected EOF in chunk payload"));
            }
            extend_sensitive(&mut raw, &buffer[..read]);
        }
        extend_sensitive(&mut decoded, &raw[cursor..cursor + chunk_len]);
        if &raw[cursor + chunk_len..cursor + chunk_len + 2] != b"\r\n" {
            return Err(HttpError::new(400, "missing CRLF after chunk payload"));
        }
        cursor = need;
        if cursor > 65_536 {
            raw.drain(..cursor);
            cursor = 0;
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResponseShape {
    Chat,
    Completions,
    Responses,
}

pub(crate) struct ScrubJson(Option<Value>);

#[derive(Clone, Copy, PartialEq)]
enum PolicyScope {
    Envelope,
    Request,
    None,
}

#[derive(Clone, Copy)]
struct JsonSource<'a> {
    original: &'a [u8],
    structural: &'a [u8],
    policy: PolicyScope,
}

impl ScrubJson {
    pub(crate) fn parse(input: &[u8]) -> serde_json::Result<Self> {
        use serde::de::DeserializeSeed;
        let mut masked = Zeroizing::new(Vec::new());
        let structural = if input.contains(&b'\\') {
            masked.extend_from_slice(input);
            let mut escaped = false;
            for byte in masked.iter_mut() {
                if escaped {
                    if matches!(*byte, b'\\' | b'"') {
                        *byte = b'_';
                    }
                    escaped = false;
                } else if *byte == b'\\' {
                    *byte = b'_';
                    escaped = true;
                }
            }
            masked.as_slice()
        } else {
            input
        };
        let source = JsonSource {
            original: input,
            structural,
            policy: PolicyScope::Envelope,
        };
        let mut parser = serde_json::Deserializer::from_slice(structural);
        let value = source.deserialize(&mut parser)?;
        parser.end()?;
        Ok(value)
    }
}

impl JsonSource<'_> {
    fn decode<E: serde::de::Error>(self, value: &str) -> Result<String, E> {
        if self.original.as_ptr() == self.structural.as_ptr() {
            return Ok(value.to_owned());
        }
        let offset = value
            .as_ptr()
            .addr()
            .checked_sub(self.structural.as_ptr().addr());
        offset
            .and_then(|start| self.original.get(start..start.checked_add(value.len())?))
            .and_then(|bytes| std::str::from_utf8(bytes).ok())
            .and_then(decode_json_string)
            .ok_or_else(|| E::custom("invalid JSON escape"))
    }
}

fn decode_json_string(mut text: &str) -> Option<String> {
    fn unit(text: &mut &str) -> Option<u16> {
        let (digits, rest) = text.split_at_checked(4)?;
        if !digits.as_bytes().iter().all(u8::is_ascii_hexdigit) {
            return None;
        }
        *text = rest;
        u16::from_str_radix(digits, 16).ok()
    }

    let mut output = Zeroizing::new(String::with_capacity(text.len()));
    while let Some((prefix, suffix)) = text.split_once('\\') {
        output.push_str(prefix);
        let (code, rest) = suffix.split_at_checked(1)?;
        text = rest;
        output.push(match code {
            "\"" => '"',
            "\\" => '\\',
            "/" => '/',
            "b" => '\x08',
            "f" => '\x0c',
            "n" => '\n',
            "r" => '\r',
            "t" => '\t',
            "u" => {
                let first = unit(&mut text)?;
                if (0xd800..=0xdbff).contains(&first) {
                    text = text.strip_prefix("\\u")?;
                    let second = unit(&mut text)?;
                    char::decode_utf16([first, second]).next()?.ok()?
                } else {
                    char::from_u32(u32::from(first))?
                }
            }
            _ => return None,
        });
    }
    output.push_str(text);
    Some(std::mem::take(&mut *output))
}

impl<'de> serde::de::DeserializeSeed<'de> for JsonSource<'de> {
    type Value = ScrubJson;

    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> serde::de::Visitor<'de> for JsonSource<'de> {
    type Value = ScrubJson;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a JSON value")
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(ScrubJson::new(Value::Null))
    }

    fn visit_bool<E>(self, value: bool) -> Result<Self::Value, E> {
        Ok(ScrubJson::new(value.into()))
    }

    fn visit_i64<E>(self, value: i64) -> Result<Self::Value, E> {
        Ok(ScrubJson::new(value.into()))
    }

    fn visit_u64<E>(self, value: u64) -> Result<Self::Value, E> {
        Ok(ScrubJson::new(value.into()))
    }

    fn visit_f64<E>(self, value: f64) -> Result<Self::Value, E> {
        Ok(ScrubJson::new(value.into()))
    }

    fn visit_borrowed_str<E: serde::de::Error>(self, value: &'de str) -> Result<Self::Value, E> {
        Ok(ScrubJson::new(Value::String(self.decode(value)?)))
    }

    fn visit_seq<S: serde::de::SeqAccess<'de>>(self, mut seq: S) -> Result<Self::Value, S::Error> {
        let mut array = ScrubJson::new(Value::Array(Vec::new()));
        while let Some(item) = seq.next_element_seed(Self {
            policy: PolicyScope::None,
            ..self
        })? {
            array.as_array_mut().expect("array").push(item.into_inner());
        }
        Ok(array)
    }

    fn visit_map<M: serde::de::MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
        let mut object = ScrubJson::new(Value::Object(serde_json::Map::new()));
        while let Some(key) = map.next_key::<&str>()? {
            let mut key = Zeroizing::new(self.decode::<M::Error>(key)?);
            let envelope = self.policy == PolicyScope::Envelope
                && matches!(key.as_str(), "request" | "response");
            let policy = if envelope {
                PolicyScope::Request
            } else {
                PolicyScope::None
            };
            let value = map.next_value_seed(Self { policy, ..self })?;
            let fields = object.as_object_mut().expect("object");
            if let Some(previous) = fields.get_mut(key.as_str()) {
                if self.policy != PolicyScope::None
                    && (envelope
                        || key.eq_ignore_ascii_case("no_store")
                        || key.eq_ignore_ascii_case("store")
                        || key.eq_ignore_ascii_case("cache_tier"))
                    && previous != &*value
                {
                    return Err(serde::de::Error::custom(
                        "conflicting duplicate request field",
                    ));
                }
                scrub_json(previous);
                *previous = value.into_inner();
            } else {
                fields.insert(std::mem::take(&mut *key), value.into_inner());
            }
        }
        Ok(object)
    }
}

struct SensitiveBytes(Zeroizing<Vec<u8>>);

impl SensitiveBytes {
    fn new() -> Self {
        Self(Zeroizing::new(Vec::with_capacity(512)))
    }

    async fn write_sse<W: AsyncWrite + Unpin>(
        &mut self,
        stream: &mut W,
        value: &impl serde::Serialize,
    ) -> Result<()> {
        use std::io::Write as _;
        const HEX: usize = size_of::<usize>() * 2;
        self.0.resize(HEX, 0);
        extend_sensitive(&mut self.0, b"\r\ndata: ");
        serde_json::to_writer(&mut *self, value)?;
        extend_sensitive(&mut self.0, b"\n\n\r\n");
        let bytes = self.0.len() - HEX - 4;
        let start = HEX - bytes.ilog2() as usize / 4 - 1;
        write!(&mut self.0[start..HEX], "{bytes:X}")?;
        let result = stream.write_all(&self.0[start..]).await;
        self.0.as_mut_slice().zeroize();
        self.0.clear();
        result?;
        stream.flush().await?;
        Ok(())
    }
}

impl std::io::Write for SensitiveBytes {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        extend_sensitive(&mut self.0, data);
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

pub(crate) fn json_bytes(value: &Value) -> Result<Zeroizing<Vec<u8>>> {
    encode_json(value)
}

fn encode_json(value: &impl serde::Serialize) -> Result<Zeroizing<Vec<u8>>> {
    let mut writer = SensitiveBytes::new();
    serde_json::to_writer(&mut writer, value)?;
    Ok(writer.0)
}

impl ScrubJson {
    pub(crate) fn new(value: Value) -> Self {
        Self(Some(value))
    }

    pub(crate) fn into_inner(mut self) -> Value {
        self.0.take().expect("scrubbed JSON value missing")
    }
}

impl std::ops::Deref for ScrubJson {
    type Target = Value;

    fn deref(&self) -> &Self::Target {
        self.0.as_ref().expect("scrubbed JSON value missing")
    }
}

impl std::ops::DerefMut for ScrubJson {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.0.as_mut().expect("scrubbed JSON value missing")
    }
}

impl Drop for ScrubJson {
    fn drop(&mut self) {
        if let Some(value) = self.0.as_mut() {
            crate::contracts::scrub_json(value);
        }
    }
}

struct CancelOnDrop(CancellationToken);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

struct GenCtx {
    engine: SharedEngine,
    config: ServerConfig,
    tokenizer: Arc<Tokenizer>,
    next_request: Arc<AtomicU64>,
}

struct SseOpts {
    shape: ResponseShape,
    no_store: bool,
    include_usage: bool,
    keep_alive: bool,
}

async fn wait_for_disconnect(
    stream: &TcpStream,
    leftover: &mut Vec<u8>,
    limit: usize,
    keep_alive: bool,
) {
    let mut buffer = Zeroizing::new([0u8; 1024]);
    loop {
        let Ok(ready) = stream.ready(tokio::io::Interest::READABLE).await else {
            return;
        };
        if ready.is_read_closed() || ready.is_error() {
            return;
        }
        let available = if keep_alive {
            limit.saturating_sub(leftover.len()).min(buffer.len())
        } else {
            buffer.len()
        };
        if available == 0 {
            match stream.peek(&mut buffer[..1]).await {
                Ok(0) | Err(_) => return,
                Ok(_) => tokio::time::sleep(Duration::from_millis(2)).await,
            }
            continue;
        }
        match stream.try_read(&mut buffer[..available]) {
            Ok(0) => return,
            Ok(n) => {
                if keep_alive {
                    extend_sensitive(leftover, &buffer[..n]);
                }
                tokio::task::yield_now().await;
            }
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => continue,
            Err(_) => return,
        }
    }
}

async fn handle_generation(
    mut stream: TcpStream,
    leftover: &mut Zeroizing<Vec<u8>>,
    mut request: HttpRequest,
    ctx: GenCtx,
    shape: ResponseShape,
    keep_alive: bool,
) -> Result<Option<TcpStream>> {
    let GenCtx {
        engine,
        config,
        tokenizer,
        next_request,
    } = ctx;
    let parsed_body = ScrubJson::parse(&request.body);
    request.body.zeroize();
    let body = match parsed_body {
        Ok(body) => body,
        Err(_) => {
            write_json_conn(
                &mut stream,
                400,
                &json!({"error": "invalid JSON request body"}),
                false,
                keep_alive,
            )
            .await?;
            return Ok(keep_alive.then_some(stream));
        }
    };
    let body =
        match apply_request_policy_scrubbed(body, &request.headers, config.default_cache_tier) {
            Ok(body) => body,
            Err(error) => {
                write_json_conn(
                    &mut stream,
                    400,
                    &json!({"error": error.to_string()}),
                    false,
                    keep_alive,
                )
                .await?;
                return Ok(keep_alive.then_some(stream));
            }
        };
    let request_id = format!("req-{}", next_request.fetch_add(1, Ordering::Relaxed));
    let streaming = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let include_usage = body
        .get("stream_options")
        .and_then(|opts| opts.get("include_usage"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let wire_limit = config
        .max_header_bytes
        .saturating_add(config.max_body_bytes);
    let parse_id = request_id.clone();
    let body = ScrubJson::new(body);
    let parsed = tokio::select! {
        biased;
        _ = wait_for_disconnect(&stream, leftover, wire_limit, keep_alive) => return Ok(None),
        result = async move {
            let (tier, no_store) = crate::engine::parse_cache_mode(&request.headers, Some(&body))?;
            let private = tier != CacheTier::Standard || no_store;
            let permit = tokenizer.request_permit(&body, private).await?;
            tokio::task::spawn_blocking(move || {
                let _permit = permit;
                match shape {
        ResponseShape::Chat => chat_request_from_owned_json_with_tokenizer(
            &parse_id,
            body.into_inner(),
            &request.headers,
            &tokenizer,
        ),
        ResponseShape::Completions => completion_request_from_owned_json_with_tokenizer(
            &parse_id,
            body.into_inner(),
            &request.headers,
            &tokenizer,
        ),
        ResponseShape::Responses => responses_request_from_owned_json_with_tokenizer(
            &parse_id,
            body.into_inner(),
            &request.headers,
            &tokenizer,
        ),
    }.map(Zeroizing::new)
            }).await.context("input processing failed")?
        } => result,
    };
    let spec = match parsed {
        Ok(spec) => spec,
        Err(error) => {
            write_json_conn(
                &mut stream,
                400,
                &json!({"error": error.to_string()}),
                false,
                keep_alive,
            )
            .await?;
            return Ok(keep_alive.then_some(stream));
        }
    };
    let health = match engine.health() {
        Ok(health) => health,
        Err(error) => {
            write_json_conn(
                &mut stream,
                500,
                &json!({"error": error.to_string()}),
                false,
                keep_alive,
            )
            .await?;
            return Ok(keep_alive.then_some(stream));
        }
    };
    if !health.ready_state.allows_text() {
        write_json_conn(
            &mut stream,
            503,
            &json!({"error": "text weights are not ready"}),
            false,
            keep_alive,
        )
        .await?;
        return Ok(keep_alive.then_some(stream));
    }
    if !spec.images.is_empty() && !health.ready_state.allows_vision() {
        write_json_conn(
            &mut stream,
            503,
            &json!({"error": "vision weights are not ready"}),
            false,
            keep_alive,
        )
        .await?;
        return Ok(keep_alive.then_some(stream));
    }
    let no_store = spec.run_identity.no_store;
    let capacity = health.kv_total_pages as usize * PAGE_TOKENS as usize;
    if spec
        .token_ids
        .len()
        .checked_add(spec.max_new_tokens as usize)
        .is_none_or(|n| n > capacity)
    {
        write_json_conn(
            &mut stream,
            400,
            &json!({"error": format!("request exceeds the {capacity}-token KV budget")}),
            no_store,
            keep_alive,
        )
        .await?;
        return Ok(keep_alive.then_some(stream));
    }
    let cancellation = CancellationToken::new();
    let cancel_on_drop = CancelOnDrop(cancellation.clone());
    let disconnect_identity =
        (spec.cache_tier != CacheTier::TrueZdr).then(|| Zeroizing::new(spec.run_identity.clone()));
    let events = match engine.submit_transport(spec, cancellation) {
        Ok(events) => events,
        Err(error) => {
            write_json_conn(
                &mut stream,
                if error.is::<QueueFull>() { 429 } else { 500 },
                &json!({"error": error.to_string()}),
                no_store,
                keep_alive,
            )
            .await?;
            return Ok(keep_alive.then_some(stream));
        }
    };
    let (reader, mut writer) = stream.split();
    let mut disconnected = false;
    let result = {
        let generation = async {
            if streaming {
                write_sse(
                    &mut writer,
                    request_id,
                    config.model_id,
                    events,
                    SseOpts {
                        shape,
                        no_store,
                        include_usage,
                        keep_alive,
                    },
                )
                .await
            } else {
                write_non_streaming(
                    &mut writer,
                    request_id,
                    config.model_id,
                    events,
                    shape,
                    no_store,
                    keep_alive,
                )
                .await
            }
        };
        tokio::pin!(generation);
        let disconnect = wait_for_disconnect(reader.as_ref(), leftover, wire_limit, keep_alive);
        tokio::select! {
            biased;
            _ = disconnect => {
                disconnected = true;
                Ok(())
            }
            result = generation => result,
        }
    };
    drop(cancel_on_drop);
    if disconnected || result.is_err() {
        tokio::task::spawn_blocking(move || {
            engine.complete_disconnect(disconnect_identity.map(|mut id| std::mem::take(&mut *id)))
        })
        .await
        .context("disconnect cleanup task failed")??;
        result?;
        return Ok(None);
    }
    Ok(keep_alive.then_some(stream))
}

fn token_error(event: &TokenEvent) -> Option<(u16, String)> {
    match event {
        TokenEvent::Error { message, retryable } => {
            Some((if *retryable { 503 } else { 500 }, message.clone()))
        }
        _ => None,
    }
}

async fn write_non_streaming<W>(
    stream: &mut W,
    request_id: String,
    model: String,
    mut events: tokio::sync::mpsc::Receiver<Zeroizing<TokenEvent>>,
    shape: ResponseShape,
    no_store: bool,
    keep_alive: bool,
) -> Result<()>
where
    W: AsyncWrite + Unpin,
{
    let mut completion = Completion::default();
    let mut finished = false;
    while let Some(event) = events.recv().await {
        if let Some((status, message)) = token_error(&event) {
            return write_json_conn(
                stream,
                status,
                &json!({"error": message}),
                no_store,
                keep_alive,
            )
            .await;
        }
        match completion.accept(event, None) {
            Ok(output) => {
                if output.done {
                    finished = true;
                    break;
                }
            }
            Err(error) => {
                return write_json_conn(
                    stream,
                    500,
                    &json!({"error": error.to_string()}),
                    no_store,
                    keep_alive,
                )
                .await;
            }
        }
    }
    if !finished {
        return write_json_conn(
            stream,
            500,
            &json!({"error": "generation ended without a terminal event"}),
            no_store,
            keep_alive,
        )
        .await;
    }
    let mut response = ScrubJson::new(match shape {
        ResponseShape::Chat => json!({
            "id": request_id,
            "object": "chat.completion",
            "created": now_seconds(),
            "model": model,
            "choices": [{
                "index": 0,
                "message": Value::Null,
                "finish_reason": completion.finish_reason_name()
            }],
            "usage": completion.usage_json()?
        }),
        ResponseShape::Completions => json!({
            "id": request_id,
            "object": "text_completion",
            "created": now_seconds(),
            "model": model,
            "choices": [{
                "index": 0,
                "text": completion.content,
                "logprobs": Value::Null,
                "finish_reason": completion.finish_reason_name()
            }],
            "usage": completion.usage_json()?
        }),
        ResponseShape::Responses => json!({
            "id": request_id,
            "object": "response",
            "created_at": now_seconds(),
            "status": "completed",
            "model": model,
            "output": [{
                "id": format!("msg-{request_id}"),
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{
                    "type": "output_text",
                    "text": completion.content
                }]
            }],
            "usage": completion.responses_usage_json()
        }),
    });
    if shape == ResponseShape::Chat {
        response["choices"][0]["message"] = completion.message_json();
    }
    write_json_conn(stream, 200, &response, no_store, keep_alive).await
}

async fn write_sse<W>(
    stream: &mut W,
    request_id: String,
    model: String,
    mut events: tokio::sync::mpsc::Receiver<Zeroizing<TokenEvent>>,
    opts: SseOpts,
) -> Result<()>
where
    W: AsyncWrite + Unpin,
{
    let SseOpts {
        shape,
        no_store,
        include_usage,
        keep_alive,
    } = opts;
    let created = now_seconds();
    let mut frame = SensitiveBytes::new();
    let cache_control = if no_store {
        "Cache-Control: no-cache, no-store"
    } else {
        "Cache-Control: no-cache"
    };
    let connection = if keep_alive { "keep-alive" } else { "close" };
    let sse_headers = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n{cache_control}\r\nConnection: {connection}\r\nTransfer-Encoding: chunked\r\nX-Accel-Buffering: no\r\n\r\n"
    );
    let mut headers_written = false;
    let first_event = loop {
        match tokio::time::timeout(SSE_KEEPALIVE_INTERVAL, events.recv()).await {
            Ok(Some(event)) => break event,
            Ok(None) => {
                if !headers_written {
                    return write_json_conn(
                        stream,
                        500,
                        &json!({"error": "generation ended without a terminal event"}),
                        no_store,
                        keep_alive,
                    )
                    .await;
                }
                frame
                    .write_sse(
                        stream,
                        &json!({"error": "generation ended without a terminal event"}),
                    )
                    .await?;
                stream.write_all(b"0\r\n\r\n").await?;
                stream.flush().await?;
                return Ok(());
            }
            Err(_) => {
                if !headers_written {
                    stream.write_all(sse_headers.as_bytes()).await?;
                    headers_written = true;
                }
                write_sse_comment(stream, "keepalive").await?;
            }
        }
    };
    let mut completion = Completion::default();
    if let Some((status, message)) = token_error(&first_event) {
        if !headers_written {
            return write_json_conn(
                stream,
                status,
                &json!({"error": message}),
                no_store,
                keep_alive,
            )
            .await;
        }
        frame.write_sse(stream, &json!({"error": message})).await?;
        stream.write_all(b"0\r\n\r\n").await?;
        stream.flush().await?;
        return Ok(());
    }
    let mut first_output = match completion.accept(first_event, Some(shape)) {
        Ok(output) => output,
        Err(error) => {
            if !headers_written {
                return write_json_conn(
                    stream,
                    500,
                    &json!({"error": error.to_string()}),
                    no_store,
                    keep_alive,
                )
                .await;
            }
            frame
                .write_sse(stream, &json!({"error": error.to_string()}))
                .await?;
            stream.write_all(b"0\r\n\r\n").await?;
            stream.flush().await?;
            return Ok(());
        }
    };
    if !headers_written {
        stream.write_all(sse_headers.as_bytes()).await?;
    }
    if shape == ResponseShape::Chat {
        first_output.delta["role"] = json!("assistant");
    }
    let mut pending = Some(first_output);
    let mut finished = false;
    let mut failed = false;
    loop {
        let output = match pending.take() {
            Some(output) => output,
            None => {
                let event = loop {
                    match tokio::time::timeout(SSE_KEEPALIVE_INTERVAL, events.recv()).await {
                        Ok(Some(event)) => break Some(event),
                        Ok(None) => break None,
                        Err(_) => write_sse_comment(stream, "keepalive").await?,
                    }
                };
                let Some(event) = event else {
                    break;
                };
                if let Some((_, message)) = token_error(&event) {
                    frame.write_sse(stream, &json!({"error": message})).await?;
                    failed = true;
                    break;
                }
                match completion.accept(event, Some(shape)) {
                    Ok(output) => output,
                    Err(error) => {
                        frame
                            .write_sse(stream, &json!({"error": error.to_string()}))
                            .await?;
                        failed = true;
                        break;
                    }
                }
            }
        };
        let done = output.done;
        if shape == ResponseShape::Responses {
            let chunk = ScrubJson::new(if done {
                json!({
                    "type": "response.completed",
                    "response": {
                        "id": request_id.clone(),
                        "object": "response",
                        "created_at": created,
                        "status": "completed",
                        "model": model.clone(),
                        "output": [{
                            "id": format!("msg-{request_id}"),
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [{
                                "type": "output_text",
                                "text": completion.content
                            }]
                        }],
                        "usage": completion.responses_usage_json()
                    }
                })
            } else {
                json!({
                    "type": "response.output_text.delta",
                    "item_id": format!("msg-{request_id}"),
                    "output_index": 0,
                    "content_index": 0,
                    "delta": output.text
                })
            });
            frame.write_sse(stream, &*chunk).await?;
        } else {
            let finish_reason = done.then_some(completion.finish_reason_name());
            let (object, choice) = if shape == ResponseShape::Chat {
                (
                    "chat.completion.chunk",
                    StreamChoice::Chat {
                        index: 0,
                        delta: &output.delta,
                        finish_reason,
                    },
                )
            } else {
                (
                    "text_completion",
                    StreamChoice::Text {
                        index: 0,
                        text: &output.text,
                        logprobs: (),
                        finish_reason,
                    },
                )
            };
            frame
                .write_sse(
                    stream,
                    &StreamChunk {
                        id: &request_id,
                        object,
                        created,
                        model: &model,
                        choices: [choice],
                        usage: (done && include_usage)
                            .then(|| completion.usage_json())
                            .transpose()?,
                    },
                )
                .await?;
        }
        if done {
            finished = true;
            stream.write_all(b"E\r\ndata: [DONE]\n\n\r\n").await?;
            break;
        }
    }
    if !finished && !failed {
        frame
            .write_sse(
                stream,
                &json!({"error": "generation ended without a terminal event"}),
            )
            .await?;
    }
    stream.write_all(b"0\r\n\r\n").await?;
    stream.flush().await?;
    Ok(())
}

async fn write_sse_comment<W>(stream: &mut W, comment: &str) -> Result<()>
where
    W: AsyncWrite + Unpin,
{
    let data = format!(": {comment}\n\n");
    let mut frame = Vec::with_capacity(data.len() + 16);
    use std::io::Write as _;
    write!(&mut frame, "{:X}\r\n{data}\r\n", data.len())?;
    stream.write_all(&frame).await?;
    stream.flush().await?;
    Ok(())
}

#[derive(serde::Serialize)]
struct StreamChunk<'a> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: [StreamChoice<'a>; 1],
    usage: Option<Value>,
}

#[derive(serde::Serialize)]
#[serde(untagged)]
enum StreamChoice<'a> {
    Chat {
        index: u8,
        delta: &'a Value,
        finish_reason: Option<&'static str>,
    },
    Text {
        index: u8,
        text: &'a str,
        logprobs: (),
        finish_reason: Option<&'static str>,
    },
}

#[derive(Default)]
struct Completion {
    content: String,
    reasoning: String,
    tool_calls: Vec<ToolCallEntry>,
    usage: TokenUsage,
    cached_tokens: u64,
    cache_hit_ratio: f32,
    finish_reason: FinishReason,
}

#[derive(Default)]
struct ToolCallEntry {
    index: usize,
    id: String,
    name: String,
    arguments: String,
}

impl ToolCallEntry {
    fn json(&self) -> Value {
        json!({
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments}
        })
    }
}

struct EventOutput {
    delta: Value,
    text: String,
    done: bool,
}

impl Drop for Completion {
    fn drop(&mut self) {
        self.content.zeroize();
        self.reasoning.zeroize();
        for call in &mut self.tool_calls {
            call.id.zeroize();
            call.name.zeroize();
            call.arguments.zeroize();
        }
    }
}

impl Drop for EventOutput {
    fn drop(&mut self) {
        scrub_json(&mut self.delta);
        self.text.zeroize();
    }
}

impl Completion {
    fn accept(
        &mut self,
        mut event: Zeroizing<TokenEvent>,
        stream: Option<ResponseShape>,
    ) -> Result<EventOutput> {
        match &mut *event {
            TokenEvent::Token { text, .. } => {
                if matches!(stream, None | Some(ResponseShape::Responses)) {
                    push_sensitive(&mut self.content, text);
                }
                let mut delta = Value::Null;
                if stream == Some(ResponseShape::Chat) {
                    delta["content"] = Value::String(std::mem::take(text));
                }
                Ok(EventOutput {
                    delta,
                    text: std::mem::take(text),
                    done: false,
                })
            }
            TokenEvent::ReasoningToken { text, .. } => {
                let mut delta = Value::Null;
                if stream.is_none() {
                    push_sensitive(&mut self.reasoning, text);
                } else if stream == Some(ResponseShape::Chat) {
                    delta["reasoning_content"] = Value::String(std::mem::take(text));
                }
                Ok(EventOutput {
                    delta,
                    text: String::new(),
                    done: false,
                })
            }
            TokenEvent::ToolCallDelta {
                call_id,
                arguments_delta,
            } => {
                let (index, name) = split_tool_call_id(call_id)
                    .unwrap_or((self.tool_calls.len(), call_id.as_str()));
                let delta = if let Some(call) =
                    self.tool_calls.iter_mut().find(|c| c.index == index)
                {
                    if stream.is_none() {
                        push_sensitive(&mut call.arguments, arguments_delta);
                    }
                    let mut delta = json!({"tool_calls":[{"index":index}]});
                    delta["tool_calls"][0]["function"]["arguments"] =
                        Value::String(std::mem::take(arguments_delta));
                    delta
                } else {
                    let mut bytes = [0u8; 12];
                    getrandom::getrandom(&mut bytes)
                        .map_err(|_| anyhow::anyhow!("tool call ID generation failed"))?;
                    let id = format!("call_{}", URL_SAFE_NO_PAD.encode(bytes));
                    let mut delta = json!({
                        "tool_calls": [{
                            "index": index,
                            "type": "function",
                            "function": {"name": name}
                        }]
                    });
                    self.tool_calls.push(if stream.is_none() {
                        ToolCallEntry {
                            index,
                            id: id.clone(),
                            name: name.to_string(),
                            arguments: arguments_delta.clone(),
                        }
                    } else {
                        ToolCallEntry {
                            index,
                            ..Default::default()
                        }
                    });
                    let call = &mut delta["tool_calls"][0];
                    call["id"] = Value::String(id);
                    call["function"]["arguments"] = Value::String(std::mem::take(arguments_delta));
                    delta
                };
                Ok(EventOutput {
                    delta,
                    text: String::new(),
                    done: false,
                })
            }
            TokenEvent::Done {
                finish_reason,
                usage,
                cached_tokens,
                cache_hit_ratio,
                ..
            } => {
                self.usage = *usage;
                self.cached_tokens = *cached_tokens;
                self.cache_hit_ratio = *cache_hit_ratio;
                self.finish_reason =
                    if !self.tool_calls.is_empty() && *finish_reason == FinishReason::Stop {
                        FinishReason::ToolCall
                    } else {
                        *finish_reason
                    };
                Ok(EventOutput {
                    delta: json!({}),
                    text: String::new(),
                    done: true,
                })
            }
            TokenEvent::Error { message, .. } => bail!("{message}"),
        }
    }

    fn message_json(&self) -> Value {
        let mut message = json!({
            "role": "assistant",
            "content": self.content
        });
        if !self.reasoning.is_empty() {
            message["reasoning_content"] = Value::String(self.reasoning.clone());
        }
        if !self.tool_calls.is_empty() {
            message["tool_calls"] =
                Value::Array(self.tool_calls.iter().map(ToolCallEntry::json).collect());
        }
        message
    }

    fn usage_json(&self) -> Result<Value> {
        let mut usage = serde_json::to_value(self.usage)?;
        usage["cached_tokens"] = json!(self.cached_tokens);
        usage["cache_hit_ratio"] = json!(self.cache_hit_ratio);
        usage["prompt_tokens_details"] = json!({
            "cached_tokens": self.cached_tokens
        });
        usage["completion_tokens_details"] = json!({
            "reasoning_tokens": self.usage.reasoning_tokens
        });
        Ok(usage)
    }

    fn responses_usage_json(&self) -> Value {
        json!({
            "input_tokens": self.usage.prompt_tokens,
            "input_tokens_details": {
                "cached_tokens": self.cached_tokens
            },
            "output_tokens": self.usage.completion_tokens,
            "output_tokens_details": {
                "reasoning_tokens": self.usage.reasoning_tokens
            },
            "total_tokens": self.usage.total_tokens
        })
    }

    fn finish_reason_name(&self) -> &'static str {
        finish_reason(self.finish_reason)
    }
}

pub fn apply_request_policy(
    body: Value,
    headers: &[(String, String)],
    tier: CacheTier,
) -> Result<Value> {
    apply_request_policy_scrubbed(ScrubJson::new(body), headers, tier)
}

fn apply_request_policy_scrubbed(
    mut body: ScrubJson,
    headers: &[(String, String)],
    tier: CacheTier,
) -> Result<Value> {
    let policy = CacheDirectives::parse(headers, Some(&body))?;
    if let Some(fields) = body.as_object_mut() {
        policy.apply(fields, Some(tier));
    }
    Ok(body.into_inner())
}

#[derive(serde::Serialize)]
struct OfficialChat<'a> {
    messages: &'a [Value],
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<&'a Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<&'a Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    continue_final_message: Option<&'a Value>,
}

fn official_images(messages: &[Value]) -> Result<Vec<ImageInput>> {
    let mut ordered = Vec::new();
    let mut assistant = &[][..];
    for (block, group) in messages
        .chunk_by(|a, b| a.get("role") == b.get("role"))
        .enumerate()
    {
        let role = group[0].get("role").and_then(Value::as_str);
        if role == Some("assistant") {
            assistant = group;
        }
        for message in group {
            let Some(parts) = message.get("content").and_then(Value::as_array) else {
                continue;
            };
            for part in parts {
                if matches!(
                    part.get("type").and_then(Value::as_str),
                    Some("image_url" | "input_image")
                ) {
                    ensure!(
                        ordered.len() < crate::contracts::MAX_VISION_IMAGES,
                        "too many images"
                    );
                    let rank = if role == Some("tool") {
                        assistant
                            .iter()
                            .filter_map(|msg| msg.get("tool_calls")?.as_array())
                            .flatten()
                            .position(|call| call.get("id") == message.get("tool_call_id"))
                            .context("unknown tool call for image")?
                    } else {
                        0
                    };
                    ordered.push(((block, rank), part));
                }
            }
        }
    }
    ordered.sort_by_key(|(key, _)| *key);
    ordered
        .into_iter()
        .map(|(_, part)| parse_image(part, 0))
        .collect()
}

fn official_chat(
    tokenizer: &Tokenizer,
    body: &Value,
    messages: &[Value],
    private: bool,
) -> Result<(Vec<u32>, Vec<ImageInput>)> {
    let mut images = official_images(messages)?;
    crate::contracts::validate_image_batch(&images)?;
    let frame = encode_json(&OfficialChat {
        messages,
        tools: body.get("tools"),
        reasoning_effort: request_effort(body)?.map(model_effort),
        response_format: body.get("response_format"),
        continue_final_message: body.get("continue_final_message"),
    })?;
    let mut ids = Zeroizing::new(tokenizer.official_ids(&frame, body, private)?);
    let mut offset = 0;
    for image in &mut images {
        let id = crate::contracts::V15_IMG;
        let first = ids[offset..]
            .iter()
            .position(|t| *t == id)
            .context("missing image tokens")?;
        image.token_position = offset + first;
        offset = image.prompt_layout(&ids, id)?.end;
    }
    ensure!(
        !ids[offset..].contains(&crate::contracts::V15_IMG),
        "unexpected image tokens"
    );
    Ok((std::mem::take(&mut *ids), images))
}

pub fn chat_request_from_json_with_tokenizer(
    request_id: &str,
    body: &Value,
    headers: &[(String, String)],
    tokenizer: &Tokenizer,
) -> Result<RequestSpec> {
    let (cache_tier, run_identity) = parse_cache_policy(headers, Some(body))?;
    let mut run_identity = Zeroizing::new(run_identity);
    let messages = body
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("messages must be an array"))?;
    ensure!(!messages.is_empty(), "messages cannot be empty");
    let img_token = tokenizer
        .image_token_id()
        .unwrap_or(VISION_PLACEHOLDER_TOKEN);
    let (token_ids, images) = if tokenizer.uses_official() {
        official_chat(
            tokenizer,
            body,
            messages,
            cache_tier != CacheTier::Standard || run_identity.no_store,
        )?
    } else {
        fixture_chat(tokenizer, body, messages, img_token)?
    };
    let mut request = RequestSpec::new(request_id, token_ids);
    request.vision_placeholder_token = img_token;
    request.cache_tier = cache_tier;
    request.run_identity = std::mem::take(&mut *run_identity);
    request.images = images;
    validate_fields(request, body, headers)
}

fn fixture_chat(
    tokenizer: &Tokenizer,
    body: &Value,
    messages: &[Value],
    img_token: u32,
) -> Result<(Vec<u32>, Vec<ImageInput>)> {
    let mut token_ids = Zeroizing::new(Vec::new());
    let mut images = Vec::new();
    let mut pending = Zeroizing::new(String::new());
    if tokenizer.has_settings() {
        push_sensitive(&mut pending, "<s>");
    }
    let mut system_parts = Vec::new();
    let mut non_system = Vec::new();
    for message in messages {
        let role = message
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("user");
        if matches!(role, "system" | "developer") {
            system_parts.push(message);
        } else {
            non_system.push(message);
        }
    }
    for sys in system_parts {
        push_sensitive(&mut pending, "[SYSTEM_PROMPT]");
        append_message_content(
            sys,
            tokenizer,
            img_token,
            &mut pending,
            &mut token_ids,
            &mut images,
        )?;
        push_sensitive(&mut pending, "[/SYSTEM_PROMPT]");
    }
    if let Some(tools) = body.get("tools").and_then(Value::as_array)
        && !tools.is_empty()
    {
        push_sensitive(&mut pending, "[AVAILABLE_TOOLS]");
        push_sensitive(&mut pending, &Zeroizing::new(serde_json::to_string(tools)?));
        push_sensitive(&mut pending, "[/AVAILABLE_TOOLS]");
        flush_prompt_text(tokenizer, &mut pending, &mut token_ids);
    }
    if tokenizer.has_settings() {
        let effort = model_effort(request_effort(body)?.unwrap_or_default());
        push_sensitive(
            &mut pending,
            &format!(r#"[MODEL_SETTINGS]{{"reasoning_effort": "{effort}"}}[/MODEL_SETTINGS]"#),
        );
    }
    for message in non_system {
        let role = message
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("user");
        match role {
            "assistant" => {
                if let Some(content) = message.get("content")
                    && !content.is_null()
                {
                    append_message_content(
                        message,
                        tokenizer,
                        img_token,
                        &mut pending,
                        &mut token_ids,
                        &mut images,
                    )?;
                }
                if let Some(tool_calls) = message.get("tool_calls").and_then(Value::as_array)
                    && !tool_calls.is_empty()
                {
                    push_sensitive(&mut pending, "[TOOL_CALLS]");
                    push_sensitive(
                        &mut pending,
                        &Zeroizing::new(serde_json::to_string(tool_calls)?),
                    );
                }
                push_sensitive(&mut pending, "</s>");
                flush_prompt_text(tokenizer, &mut pending, &mut token_ids);
            }
            "tool" => {
                let call_id = message
                    .get("tool_call_id")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let content_str = Zeroizing::new(match message.get("content") {
                    Some(Value::String(text)) => text.clone(),
                    Some(Value::Null) | None => String::new(),
                    Some(other) => serde_json::to_string(other)?,
                });
                push_sensitive(&mut pending, "[TOOL_RESULTS]");
                let tool =
                    ScrubJson::new(json!({"call_id":call_id, "content":content_str.as_str()}));
                push_sensitive(
                    &mut pending,
                    &Zeroizing::new(serde_json::to_string(&*tool)?),
                );
                push_sensitive(&mut pending, "[/TOOL_RESULTS]");
                flush_prompt_text(tokenizer, &mut pending, &mut token_ids);
            }
            _ => {
                push_sensitive(&mut pending, "[INST]");
                append_message_content(
                    message,
                    tokenizer,
                    img_token,
                    &mut pending,
                    &mut token_ids,
                    &mut images,
                )?;
                push_sensitive(&mut pending, "[/INST]");
                flush_prompt_text(tokenizer, &mut pending, &mut token_ids);
            }
        }
    }
    flush_prompt_text(tokenizer, &mut pending, &mut token_ids);
    Ok((std::mem::take(&mut *token_ids), images))
}

fn append_message_content(
    message: &Value,
    tokenizer: &Tokenizer,
    img_token: u32,
    pending: &mut String,
    token_ids: &mut Vec<u32>,
    images: &mut Vec<ImageInput>,
) -> Result<()> {
    if tokenizer.has_settings() {
        flush_prompt_text(tokenizer, pending, token_ids);
        match message.get("content") {
            Some(Value::String(text)) => tokenizer.append_literal(text, token_ids),
            Some(Value::Array(parts)) => {
                for part in parts {
                    if matches!(
                        part.get("type").and_then(Value::as_str),
                        Some("image_url" | "input_image")
                    ) {
                        let image = parse_image(part, token_ids.len())?;
                        let columns = image.output_width as usize
                            / (crate::model_config::VISION_PATCH
                                * crate::model_config::VISION_MERGE);
                        let rows = image.embedding_count / columns;
                        crate::contracts::reserve_sensitive(
                            token_ids,
                            image.embedding_count + rows,
                        );
                        for row in 0..rows {
                            token_ids.extend(std::iter::repeat_n(img_token, columns));
                            token_ids.push(if row + 1 == rows {
                                crate::contracts::V15_IMG_END
                            } else {
                                crate::contracts::V15_IMG_BREAK
                            });
                        }
                        images.push(image);
                    }
                }
                for part in parts {
                    if let Some(text) = part.get("text").and_then(Value::as_str) {
                        tokenizer.append_literal(text, token_ids);
                    }
                }
            }
            Some(Value::Null) | None => (),
            _ => bail!("unsupported message content"),
        }
        return Ok(());
    }
    match message.get("content") {
        Some(Value::Null) | None => Ok(()),
        Some(Value::String(text)) => {
            push_sensitive(pending, text);
            Ok(())
        }
        Some(Value::Array(parts)) => {
            for part in parts {
                match part.get("type").and_then(Value::as_str) {
                    Some("text" | "input_text") => {
                        if let Some(text) = part.get("text").and_then(Value::as_str) {
                            push_sensitive(pending, text);
                        }
                    }
                    Some("image_url" | "input_image") => {
                        flush_prompt_text(tokenizer, pending, token_ids);
                        let image = parse_image(part, token_ids.len())?;
                        token_ids.extend(std::iter::repeat_n(img_token, image.embedding_count));
                        images.push(image);
                    }
                    _ => bail!("unsupported message content part"),
                }
            }
            Ok(())
        }
        _ => bail!("message content must be text, null, or an array"),
    }
}

pub fn chat_request_from_owned_json_with_tokenizer(
    request_id: &str,
    body: Value,
    headers: &[(String, String)],
    tokenizer: &Tokenizer,
) -> Result<RequestSpec> {
    let body = ScrubJson::new(body);
    chat_request_from_json_with_tokenizer(request_id, &body, headers, tokenizer)
}

pub fn completion_request_from_json_with_tokenizer(
    request_id: &str,
    body: &Value,
    headers: &[(String, String)],
    tokenizer: &Tokenizer,
) -> Result<RequestSpec> {
    let (cache_tier, run_identity) = parse_cache_policy(headers, Some(body))?;
    let mut run_identity = Zeroizing::new(run_identity);
    let mut joined = Zeroizing::new(String::new());
    let prompt = match body.get("prompt") {
        Some(Value::String(text)) => text.as_str(),
        Some(Value::Array(parts)) => {
            for part in parts {
                let text = part
                    .as_str()
                    .ok_or_else(|| anyhow::anyhow!("prompt array entries must be strings"))?;
                if !joined.is_empty() {
                    push_sensitive(&mut joined, "\n");
                }
                push_sensitive(&mut joined, text);
            }
            joined.as_str()
        }
        _ => bail!("prompt must be a string or an array of strings"),
    };
    let token_ids = if tokenizer.uses_official() {
        #[derive(serde::Serialize)]
        struct Completion<'a> {
            prompt: &'a str,
        }
        tokenizer.official_ids(
            &encode_json(&Completion { prompt })?,
            body,
            cache_tier != CacheTier::Standard || run_identity.no_store,
        )?
    } else {
        tokenizer.encode(prompt)
    };
    let mut request = RequestSpec::new(request_id, token_ids);
    request.cache_tier = cache_tier;
    request.run_identity = std::mem::take(&mut *run_identity);
    validate_fields(request, body, headers)
}

fn validate_fields(
    mut request: RequestSpec,
    body: &Value,
    headers: &[(String, String)],
) -> Result<RequestSpec> {
    let result = apply_common_fields(&mut request, body, headers)
        .and_then(|_| parse_response_format(body))
        .and_then(|schema| {
            request.json_schema = schema;
            request.validate()
        });
    if let Err(error) = result {
        request.zeroize();
        return Err(error);
    }
    Ok(request)
}

pub fn completion_request_from_owned_json_with_tokenizer(
    request_id: &str,
    body: Value,
    headers: &[(String, String)],
    tokenizer: &Tokenizer,
) -> Result<RequestSpec> {
    let body = ScrubJson::new(body);
    completion_request_from_json_with_tokenizer(request_id, &body, headers, tokenizer)
}

fn responses_request_from_owned_json_with_tokenizer(
    request_id: &str,
    body: Value,
    headers: &[(String, String)],
    tokenizer: &Tokenizer,
) -> Result<RequestSpec> {
    let mut body = ScrubJson::new(body);
    let mut messages = Vec::new();
    if let Some(instructions) = body.get("instructions").and_then(Value::as_str)
        && !instructions.is_empty()
    {
        messages.push(json!({"role": "system", "content": instructions}));
    }
    match body.get("input") {
        Some(Value::String(text)) => messages.push(json!({"role": "user", "content": text})),
        Some(Value::Array(items)) => {
            for item in items {
                if item.get("role").is_some() {
                    messages.push(item.clone());
                } else {
                    messages.push(json!({"role": "user", "content": item}));
                }
            }
        }
        _ => bail!("responses input must be a string or array"),
    }
    if let Some(object) = body.as_object_mut() {
        object.insert("messages".into(), Value::Array(messages));
        if let Some(max_out) = object.get("max_output_tokens").cloned() {
            object.entry("max_tokens").or_insert(max_out);
        }
    }
    chat_request_from_json_with_tokenizer(request_id, &body, headers, tokenizer)
}

fn apply_common_fields(
    request: &mut RequestSpec,
    body: &Value,
    headers: &[(String, String)],
) -> Result<()> {
    request.max_new_tokens = ["max_completion_tokens", "max_tokens", "max_new_tokens"]
        .into_iter()
        .filter_map(|name| body.get(name))
        .find(|value| !value.is_null())
        .map(|value| {
            let value = value
                .as_u64()
                .context("max_tokens must be an unsigned integer")?;
            u32::try_from(value).context("max_tokens exceeds u32")
        })
        .transpose()?
        .unwrap_or(request.max_new_tokens);
    for (name, target) in [
        ("temperature", &mut request.temperature),
        ("top_p", &mut request.top_p),
        ("min_p", &mut request.min_p),
    ] {
        if let Some(value) = body.get(name) {
            *target = value
                .as_f64()
                .ok_or_else(|| anyhow::anyhow!("{name} must be a number"))?
                as f32;
        }
    }
    let seed = match (body.get("seed"), body.get("random_seed")) {
        (Some(_), Some(_)) => bail!("cannot specify both seed and random_seed"),
        (Some(seed), None) => Some(seed),
        (None, seed) => seed.filter(|value| !value.is_null()),
    };
    if let Some(seed) = seed {
        request.seed = Some(
            seed.as_u64()
                .ok_or_else(|| anyhow::anyhow!("seed must be an unsigned 64-bit integer"))?,
        );
    }
    request.reasoning_effort = request_effort(body)?.unwrap_or(request.reasoning_effort);
    let priority = body
        .get("priority")
        .filter(|v| !v.is_null())
        .map(|v| v.as_str().context("priority must be a string"))
        .transpose()?;
    request.priority = header(headers, "x-request-priority")
        .or_else(|| header(headers, "x-perence-priority"))
        .or(priority)
        .map(parse_priority)
        .transpose()?
        .unwrap_or(request.priority);
    for (name, target) in [
        ("cache_read_only", &mut request.cache_read_only),
        ("is_final_turn", &mut request.is_final_turn),
        ("allow_prefix_pin", &mut request.allow_prefix_pin),
    ] {
        if let Some(value) = body.get(name) {
            *target = value
                .as_bool()
                .ok_or_else(|| anyhow::anyhow!("{name} must be a boolean"))?;
        }
    }
    if let Some(final_turn_header) = header(headers, "x-perence-final-turn") {
        request.is_final_turn = match final_turn_header.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" => false,
            _ => bail!("invalid boolean for x-perence-final-turn"),
        };
    }
    request.stop_sequences = parse_stops(body)?;
    request.mtp_depth = body
        .get("mtp_depth")
        .filter(|v| !v.is_null())
        .map(|value| {
            let depth = value
                .as_u64()
                .context("mtp_depth must be an unsigned integer")?;
            u8::try_from(depth).context("mtp_depth exceeds u8")
        })
        .transpose()?
        .unwrap_or(request.mtp_depth);
    Ok(())
}

fn request_effort(body: &Value) -> Result<Option<ReasoningEffort>> {
    let Some(value) = body.get("reasoning_effort").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let value = value
        .as_str()
        .context("reasoning_effort must be a string")?;
    Ok(Some(match value.to_ascii_lowercase().as_str() {
        "low" => ReasoningEffort::Low,
        "medium" => ReasoningEffort::Medium,
        "high" => ReasoningEffort::High,
        "max" => ReasoningEffort::Max,
        _ => bail!("unknown reasoning effort: {value}"),
    }))
}

fn model_effort(effort: ReasoningEffort) -> &'static str {
    match effort {
        ReasoningEffort::Low => "low",
        ReasoningEffort::Medium | ReasoningEffort::High => "high",
        ReasoningEffort::Max => "max",
    }
}

fn parse_priority(value: &str) -> Result<RequestPriority> {
    match value.to_ascii_lowercase().as_str() {
        "interactive" => Ok(RequestPriority::Interactive),
        "background" => Ok(RequestPriority::Background),
        _ => bail!("unknown request priority: {value}"),
    }
}

fn parse_response_format(body: &Value) -> Result<Option<Value>> {
    if let Some(schema) = body.get("json_schema") {
        return Ok(Some(schema.clone()));
    }
    let Some(format) = body.get("response_format") else {
        return Ok(None);
    };
    match format.get("type").and_then(Value::as_str) {
        Some("json_object") => Ok(Some(json!({"type": "object"}))),
        Some("json_schema") => {
            let schema = format
                .get("json_schema")
                .and_then(|schema| schema.get("schema"))
                .or_else(|| format.get("schema"))
                .ok_or_else(|| anyhow::anyhow!("JSON schema response format missing schema"))?;
            Ok(Some(schema.clone()))
        }
        Some("text") => Ok(None),
        _ => bail!("unsupported response_format"),
    }
}

fn parse_stops(body: &Value) -> Result<Vec<String>> {
    match body.get("stop") {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(stop)) => Ok(vec![stop.clone()]),
        Some(Value::Array(stops)) => stops
            .iter()
            .map(|stop| {
                stop.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| anyhow::anyhow!("stop sequences must be strings"))
            })
            .collect(),
        _ => bail!("invalid stop sequence"),
    }
}

fn flush_prompt_text(tokenizer: &Tokenizer, pending: &mut String, token_ids: &mut Vec<u32>) {
    if !pending.is_empty() {
        let encoded = tokenizer.encode(pending);
        if token_ids.is_empty() {
            *token_ids = encoded;
        } else {
            let encoded = Zeroizing::new(encoded);
            extend_sensitive(token_ids, &encoded);
        }
        pending.zeroize();
    }
}

fn parse_image(part: &Value, token_position: usize) -> Result<ImageInput> {
    let image = part.get("image_url").unwrap_or(part);
    let url = image
        .get("url")
        .and_then(Value::as_str)
        .or_else(|| image.as_str())
        .ok_or_else(|| anyhow::anyhow!("image_url missing url"))?;
    let data = url.strip_prefix("data:").ok_or_else(|| {
        anyhow::anyhow!("remote images are unsupported; supply verified JPEG or PNG bytes")
    })?;
    let (metadata, payload) = data
        .split_once(',')
        .ok_or_else(|| anyhow::anyhow!("invalid image data URL"))?;
    let mime = metadata
        .split(';')
        .next()
        .ok_or_else(|| anyhow::anyhow!("image MIME missing"))?;
    ensure!(
        matches!(mime, "image/jpeg" | "image/png"),
        "unsupported image MIME: {mime}"
    );
    ensure!(metadata.ends_with(";base64"), "image data must be base64");
    let cleaned = if payload
        .bytes()
        .any(|b| matches!(b, b'\r' | b'\n' | b' ' | b'\t'))
    {
        let mut stripped = Zeroizing::new(Vec::with_capacity(payload.len()));
        for byte in payload.bytes() {
            if !matches!(byte, b'\r' | b'\n' | b' ' | b'\t') {
                stripped.push(byte);
            }
        }
        Some(stripped)
    } else {
        None
    };
    let effective_payload: &[u8] = cleaned
        .as_deref()
        .map(Vec::as_slice)
        .unwrap_or_else(|| payload.as_bytes());
    let capacity = effective_payload.len().saturating_mul(3) / 4 + 3;
    let mut bytes = Zeroizing::new(vec![0u8; capacity]);
    let written = STANDARD.decode_slice(effective_payload, &mut bytes)?;
    bytes.truncate(written);
    if mime == "image/png" {
        ImageInput::from_png(bytes, token_position)
    } else {
        ImageInput::from_jpeg(bytes, token_position)
    }
}

#[derive(Debug)]
struct TenantMismatch;

impl std::fmt::Display for TenantMismatch {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("caller tenant does not match authenticated identity")
    }
}

impl std::error::Error for TenantMismatch {}

fn request_body(request: &HttpRequest) -> Result<Option<ScrubJson>> {
    if request.body.is_empty() {
        Ok(None)
    } else {
        let body = ScrubJson::parse(&request.body)
            .map_err(|_| anyhow::anyhow!("invalid JSON request body"))?;
        Ok(Some(body))
    }
}

fn error_kind(error: &anyhow::Error) -> &'static str {
    let msg = error.to_string().to_ascii_lowercase();
    if msg.contains("timeout") || msg.contains("timed out") {
        "timeout"
    } else if msg.contains("eof") || msg.contains("closed") {
        "eof"
    } else if msg.contains("too large") {
        "too_large"
    } else {
        "protocol"
    }
}

fn query_value(query: &str, name: &str) -> Result<Option<String>> {
    for pair in query.split('&') {
        let Some((key, value)) = pair.split_once('=') else {
            continue;
        };
        if key == name {
            return Ok(Some(percent_decode(value)?));
        }
    }
    Ok(None)
}

fn value_u64(value: &Value) -> Result<u64> {
    match value {
        Value::Number(number) => number
            .as_u64()
            .ok_or_else(|| anyhow::anyhow!("expected an unsigned integer")),
        Value::String(value) => Ok(value.parse()?),
        _ => bail!("expected an unsigned integer"),
    }
}

pub(crate) fn request_run_identity(request: &HttpRequest) -> Result<RunIdentity> {
    let body = request_body(request)?;
    request_run_identity_with_body(request, body.as_deref())
}

fn request_run_identity_with_body(
    request: &HttpRequest,
    body: Option<&Value>,
) -> Result<RunIdentity> {
    let (path, query) = request
        .path
        .split_once('?')
        .map_or((request.path.as_str(), ""), |(path, query)| (path, query));
    let raw_id = cache_run_id_from_path(path).ok_or_else(|| anyhow::anyhow!("invalid run path"))?;
    let run_id = percent_decode(raw_id)?;
    let query_tenant = query_value(query, "tenant")?;
    let caller_tenant = header(&request.headers, "x-tenant-id")
        .or_else(|| header(&request.headers, "x-perence-tenant-id"))
        .map(str::to_string);
    let body_tenant = body
        .and_then(|body| body.get("tenant_id"))
        .and_then(Value::as_str)
        .map(str::to_string);
    let tenant = if let Some(authenticated) = header(&request.headers, AUTHENTICATED_TENANT_HEADER)
    {
        if caller_tenant
            .as_deref()
            .is_some_and(|tenant| tenant != authenticated)
            || query_tenant
                .as_deref()
                .is_some_and(|tenant| tenant != authenticated)
            || body_tenant
                .as_deref()
                .is_some_and(|tenant| tenant != authenticated)
        {
            return Err(TenantMismatch.into());
        }
        authenticated.to_string()
    } else {
        caller_tenant
            .or(query_tenant)
            .or(body_tenant)
            .unwrap_or_else(|| "anonymous".into())
    };
    let mut conv_candidates = Vec::new();
    for name in ["x-conversation-id", "x-perence-conversation-id"] {
        if let Some(value) = header(&request.headers, name) {
            conv_candidates.push(value.to_string());
        }
    }
    if let Some(value) = query_value(query, "conversation_id")? {
        conv_candidates.push(value);
    }
    if let Some(value) = body
        .and_then(|body| body.get("conversation_id"))
        .and_then(Value::as_str)
    {
        conv_candidates.push(value.to_string());
    }
    let conversation_id = conv_candidates.first().cloned();
    if let Some(first) = conversation_id.as_deref() {
        ensure!(
            conv_candidates.iter().all(|candidate| candidate == first),
            "conflicting conversation identifiers"
        );
    }
    let mut tickets = Vec::new();
    for name in [
        "x-deletion-generation-ticket",
        "x-perence-deletion-generation-ticket",
    ] {
        if let Some(value) = header(&request.headers, name) {
            tickets.push(value.parse()?);
        }
    }
    for name in ["deletion_generation_ticket", "ticket"] {
        if let Some(value) = query_value(query, name)? {
            tickets.push(value.parse()?);
        }
        if let Some(value) = body
            .and_then(|body| body.get(name))
            .map(value_u64)
            .transpose()?
        {
            tickets.push(value);
        }
    }
    let deletion_generation_ticket = tickets.first().copied().unwrap_or(0);
    ensure!(
        tickets
            .iter()
            .all(|ticket| *ticket == deletion_generation_ticket),
        "conflicting deletion generation tickets"
    );
    let expected_run_sequence = optional_expected_run_sequence(request, body)?;
    let identity = RunIdentity {
        tenant,
        run_id: Some(run_id),
        conversation_id,
        deletion_generation_ticket,
        expected_run_sequence,
        no_store: false,
    };
    identity.validate()?;
    Ok(identity)
}

fn optional_expected_run_sequence(
    request: &HttpRequest,
    body: Option<&Value>,
) -> Result<Option<u64>> {
    let (_, query) = request
        .path
        .split_once('?')
        .map_or((request.path.as_str(), ""), |(path, query)| (path, query));
    let mut sequences = Vec::new();
    for name in [
        "x-expected-run-sequence",
        "x-perence-expected-run-sequence",
        "expected_run_sequence",
    ] {
        if let Some(value) = header(&request.headers, name) {
            sequences.push(value.parse()?);
        }
    }
    for name in ["expected_run_sequence", "run_sequence"] {
        if let Some(value) = query_value(query, name)? {
            sequences.push(value.parse()?);
        }
        if let Some(value) = body
            .and_then(|body| body.get(name))
            .map(value_u64)
            .transpose()?
        {
            sequences.push(value);
        }
    }
    let Some(sequence) = sequences.first().copied() else {
        return Ok(None);
    };
    ensure!(
        sequences.iter().all(|candidate| *candidate == sequence),
        "conflicting expected run sequences"
    );
    Ok(Some(sequence))
}

fn get_run(engine: &SharedEngine, request: &mut HttpRequest) -> Result<Value> {
    let body = request_body(request)?;
    request.body.zeroize();
    let identity = request_run_identity_with_body(request, body.as_deref())?;
    let sequence = engine.run_sequence(&identity)?;
    let ticket = engine.deletion_ticket(&identity)?;
    Ok(json!({
        "tenant": identity.tenant,
        "run_id": identity.run_id,
        "conversation_id": identity.conversation_id,
        "run_sequence": sequence,
        "deletion_generation_ticket": ticket
    }))
}

pub(crate) fn delete_run(engine: &SharedEngine, request: &mut HttpRequest) -> Result<Value> {
    let body = request_body(request)?;
    request.body.zeroize();
    let identity = request_run_identity_with_body(request, body.as_deref())?;
    let (sequence, ticket) = engine.delete_run_scoped(&identity)?;
    Ok(json!({
        "deleted": true,
        "tenant": identity.tenant,
        "run_id": identity.run_id,
        "conversation_id": identity.conversation_id,
        "run_sequence": sequence,
        "deletion_generation_ticket": ticket
    }))
}

fn percent_decode(value: &str) -> Result<String> {
    let bytes = value.as_bytes();
    let mut output = Vec::with_capacity(bytes.len());
    let mut index = 0usize;
    while index < bytes.len() {
        if bytes[index] == b'%' {
            ensure!(index + 2 < bytes.len(), "invalid percent encoding");
            let hex = std::str::from_utf8(&bytes[index + 1..index + 3])?;
            output.push(u8::from_str_radix(hex, 16)?);
            index += 3;
        } else {
            output.push(bytes[index]);
            index += 1;
        }
    }
    Ok(String::from_utf8(output)?)
}

pub(crate) async fn write_json<W>(stream: &mut W, status: u16, value: &Value) -> Result<()>
where
    W: AsyncWrite + Unpin,
{
    write_json_conn(stream, status, value, false, false).await
}

async fn write_json_conn<W>(
    stream: &mut W,
    status: u16,
    value: &Value,
    no_store: bool,
    keep_alive: bool,
) -> Result<()>
where
    W: AsyncWrite + Unpin,
{
    let body = json_bytes(value)?;
    let cache_control = if no_store {
        "Cache-Control: no-store\r\n"
    } else {
        ""
    };
    let connection = if keep_alive { "keep-alive" } else { "close" };
    let header = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: application/json\r\n{cache_control}Content-Length: {}\r\nConnection: {connection}\r\n\r\n",
        reason(status),
        body.len()
    );
    let mut frame = Zeroizing::new(Vec::with_capacity(header.len() + body.len()));
    frame.extend_from_slice(header.as_bytes());
    frame.extend_from_slice(&body);
    stream.write_all(&frame).await?;
    stream.flush().await?;
    Ok(())
}

async fn write_plain<W>(stream: &mut W, status: u16, body: &str, keep_alive: bool) -> Result<()>
where
    W: AsyncWrite + Unpin,
{
    let connection = if keep_alive { "keep-alive" } else { "close" };
    let response = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: text/plain; version=0.0.4; charset=utf-8\r\nContent-Length: {}\r\nConnection: {connection}\r\n\r\n{body}",
        reason(status),
        body.len()
    );
    stream.write_all(response.as_bytes()).await?;
    stream.flush().await?;
    Ok(())
}

fn metrics_text(health: &HealthSnapshot) -> String {
    let cache = &health.cache;
    let mut body = String::with_capacity(1024);
    body.push_str("# TYPE perence_ready_state gauge\n");
    body.push_str(&format!(
        "perence_ready_state {}\n",
        ready_state_ordinal(health.ready_state)
    ));
    body.push_str("# TYPE perence_boot_total_ready_ms gauge\n");
    body.push_str(&format!(
        "perence_boot_total_ready_ms {}\n",
        health.boot.total_ready_ms
    ));
    body.push_str("# TYPE perence_cache_active_slots gauge\n");
    body.push_str(&format!(
        "perence_cache_active_slots {}\n",
        cache.active_slots
    ));
    body.push_str("# TYPE perence_cache_virtual_slots gauge\n");
    body.push_str(&format!(
        "perence_cache_virtual_slots {}\n",
        cache.virtual_slots
    ));
    body.push_str("# TYPE perence_cache_hot_slots gauge\n");
    body.push_str(&format!("perence_cache_hot_slots {}\n", cache.hot_slots));
    body.push_str("# TYPE perence_cache_warm_slots gauge\n");
    body.push_str(&format!("perence_cache_warm_slots {}\n", cache.warm_slots));
    body.push_str("# TYPE perence_cache_cold_slots gauge\n");
    body.push_str(&format!("perence_cache_cold_slots {}\n", cache.cold_slots));
    body.push_str("# TYPE perence_cache_lookups_total counter\n");
    body.push_str(&format!("perence_cache_lookups_total {}\n", cache.lookups));
    body.push_str("# TYPE perence_cache_hits_total counter\n");
    body.push_str(&format!("perence_cache_hits_total {}\n", cache.hits));
    body.push_str("# TYPE perence_cache_stores_total counter\n");
    body.push_str(&format!("perence_cache_stores_total {}\n", cache.stores));
    body.push_str("# TYPE perence_cache_deletions_total counter\n");
    body.push_str(&format!(
        "perence_cache_deletions_total {}\n",
        cache.deletions
    ));
    for (name, value) in [
        ("generated_tokens", health.generated_tokens),
        ("prefilled_tokens", health.prefilled_tokens),
        ("prefill_batches", health.prefill_batches),
        ("prefill_sequences", health.prefill_sequences),
    ] {
        body.push_str(&format!(
            "# TYPE perence_{name}_total counter\nperence_{name}_total {value}\n"
        ));
    }
    body.push_str("# TYPE perence_tokens_per_second gauge\n");
    body.push_str(&format!(
        "perence_tokens_per_second {}\n",
        health.tokens_per_second
    ));
    body.push_str("# TYPE perence_prefill_tokens_per_second gauge\n");
    body.push_str(&format!(
        "perence_prefill_tokens_per_second {}\n",
        health.prefill_tok_per_s
    ));
    body.push_str("# TYPE perence_queue_depth gauge\n");
    body.push_str(&format!("perence_queue_depth {}\n", health.queue_depth));
    body.push_str("# TYPE perence_queue_wait_ms gauge\n");
    body.push_str(&format!("perence_queue_wait_ms {}\n", health.queue_wait_ms));
    body.push_str("# TYPE perence_wasted_prefill_tokens_total counter\n");
    body.push_str(&format!(
        "perence_wasted_prefill_tokens_total {}\n",
        health.wasted_prefill_tokens
    ));
    body.push_str("# TYPE perence_mtp_depth_total counter\n");
    for (depth, count) in health.mtp_depth_hist.iter().enumerate() {
        body.push_str(&format!(
            "perence_mtp_depth_total{{depth=\"{depth}\"}} {count}\n"
        ));
    }
    body.push_str("# TYPE perence_mtp_pos_drafted_total counter\n");
    for (pos, count) in health.mtp_pos_drafted.iter().enumerate() {
        body.push_str(&format!(
            "perence_mtp_pos_drafted_total{{pos=\"{pos}\"}} {count}\n"
        ));
    }
    body.push_str("# TYPE perence_mtp_pos_accepted_total counter\n");
    for (pos, count) in health.mtp_pos_accepted.iter().enumerate() {
        body.push_str(&format!(
            "perence_mtp_pos_accepted_total{{pos=\"{pos}\"}} {count}\n"
        ));
    }
    if let Some(tokens_per_watt) = health.tokens_per_watt {
        body.push_str("# TYPE perence_tokens_per_watt gauge\n");
        body.push_str(&format!("perence_tokens_per_watt {tokens_per_watt}\n"));
    }
    body
}

const fn ready_state_ordinal(state: ProgressiveReadyState) -> u8 {
    match state {
        ProgressiveReadyState::LoadingCore => 0,
        ProgressiveReadyState::TextReady => 1,
        ProgressiveReadyState::TextAndMtpReady => 2,
        ProgressiveReadyState::FullyReady => 3,
    }
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        409 => "Conflict",
        413 => "Payload Too Large",
        429 => "Too Many Requests",
        431 => "Request Header Fields Too Large",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    }
}

fn finish_reason(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Stop => "stop",
        FinishReason::Length => "length",
        FinishReason::ToolCall => "tool_calls",
        FinishReason::ContentFilter => "content_filter",
        FinishReason::Error => "error",
    }
}

fn header<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers
        .iter()
        .find(|(key, _)| key.eq_ignore_ascii_case(name))
        .map(|(_, value)| value.as_str())
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn now_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}
