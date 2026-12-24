use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use axum::http::{
    HeaderMap,
    header::{AUTHORIZATION, CACHE_CONTROL},
};
use qwen4_cache::{RunAdmission, RunDeletionFence, RunGeneration};
use qwen4_server::{
    DefaultRequestExtension,
    json_grammar::{JsonGrammarState, SchemaNode, SharedMaskCache},
    live_server::protocol::{
        EngineAdmission, OpenAiChatRequest, TokenStreamConsumer, append_json_schema_instruction,
        clamp_default_thinking_budget_for_request, extract_response_format_schema,
        parse_request_envelope_with_ext, parse_thinking_budget_header_with_ext,
        resolve_thinking_budget,
    },
    qwen4_chat::{ChatEncodeOptions, Qwen4ChatEncoder, expand_image_pad_tokens},
    qwen4_tokenizer::{IMAGE_PAD_ID, Qwen4Tokenizer},
    qwen4_vision::{
        VIT_SPATIAL_MERGE_SIZE, VisionImageInput, VisionUrlPolicy, resolve_image_input,
    },
};
use serde_json::Value;
use sha2::{Digest, Sha256};
use tokio::sync::mpsc;
use zeroize::Zeroize;

use super::{Action, Event, Job, Replies, output::Generation, responses};

pub(super) struct Prepared {
    pub job: Job,
    ticket: RunGeneration,
    schema: Option<SchemaNode>,
}

struct ImageInputs(Vec<VisionImageInput>);

impl Drop for ImageInputs {
    fn drop(&mut self) {
        for image in &mut self.0 {
            if let VisionImageInput::Bytes { bytes, .. } = image {
                bytes.zeroize();
            }
        }
    }
}

type Masks = HashMap<(String, u64), Retained>;

pub(super) struct Retained {
    data: SharedMaskCache,
    deadline: Instant,
    timer: tokio::task::AbortHandle,
}

impl Drop for Retained {
    fn drop(&mut self) {
        self.timer.abort();
    }
}

pub(super) fn retention(raw: &Value) -> Option<u64> {
    let s = raw.as_str()?;
    if !s.is_ascii() {
        return None;
    }
    qwen4_server::tool_routing::parse_cache_retention_secs(s)
}

pub(super) struct Server {
    pub model: &'static str,
    pub tok: Arc<Qwen4Tokenizer>,
    pub tx: mpsc::Sender<Job>,
    pub max_seq_len: usize,
    pub max_concurrent_slots: usize,
    pub local_cache: bool,
    pub fence: RunDeletionFence,
    pub masks: Mutex<Masks>,
}

fn field<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers
        .get(name)?
        .to_str()
        .ok()
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn scope_key(headers: &HeaderMap, tenant: Option<&str>, user: Option<&str>, run: &str) -> String {
    let mut h = Sha256::new();
    let authority = headers.get(AUTHORIZATION).map_or(&[][..], |v| v.as_bytes());
    let (kind, identity) = match (tenant, user) {
        (Some(t), _) => ("tenant", t),
        (None, Some(u)) => ("user", u),
        _ => ("local", ""),
    };
    for part in [
        authority,
        kind.as_bytes(),
        identity.as_bytes(),
        run.as_bytes(),
    ] {
        h.update(part.len().to_le_bytes());
        h.update(part);
    }
    format!("{:x}", h.finalize())
}

fn validate_headers(headers: &HeaderMap) -> Result<(), String> {
    for name in headers
        .keys()
        .map(|h| h.as_str())
        .filter(|s| *s == "authorization" || s.starts_with("x-perence-"))
    {
        let Some(value) = field(headers, name) else {
            return Err(format!("invalid {name}"));
        };
        if headers.get_all(name).iter().nth(1).is_some() {
            return Err(format!("ambiguous {name}"));
        }
        match name {
            "x-perence-cache-ttl-sec" if value.parse::<u64>().is_err() => {
                return Err(format!("invalid {name}"));
            }
            "x-perence-zdr" | "x-perence-cache-write" | "x-perence-final-turn"
                if !matches!(
                    value.to_ascii_lowercase().as_str(),
                    "true" | "1" | "yes" | "false" | "0" | "no"
                ) =>
            {
                return Err(format!("invalid {name}"));
            }
            _ => {}
        }
    }
    Ok(())
}

impl Server {
    pub fn prepare(
        &self,
        headers: &HeaderMap,
        body: &[u8],
        action: Action,
    ) -> Result<(Prepared, Generation), String> {
        validate_headers(headers)?;
        let mut req: OpenAiChatRequest =
            serde_json::from_slice(body).map_err(|e| format!("Invalid request: {e}"))?;
        if req.messages.is_empty() {
            return Err("messages must not be empty".into());
        }
        let requested = req
            .prompt_cache_retention
            .as_ref()
            .map(|v| retention(v).ok_or("invalid retention"))
            .transpose()?;
        if req.store.as_ref().is_some_and(|v| !v.is_boolean())
            || req
                .prompt_cache_key
                .as_ref()
                .is_some_and(|v| v.as_str().is_none_or(|s| s.trim().is_empty()))
        {
            return Err("invalid cache settings".into());
        }
        let no_store = !self.local_cache
            || requested == Some(0)
            || headers.get_all(CACHE_CONTROL).iter().any(|v| {
                v.to_str().map_or(true, |v| {
                    v.split(',')
                        .any(|d| d.trim().eq_ignore_ascii_case("no-store"))
                })
            });
        let max_tokens = req.effective_max_tokens();
        if max_tokens == 0 || max_tokens > self.max_seq_len {
            return Err(format!("max_tokens must be in 1..={}", self.max_seq_len));
        }
        let sampling = req.sampling_params_checked()?;
        if sampling.temperature < 0.0
            || !(0.0..=1.0).contains(&sampling.top_p)
            || !(0.0..=1.0).contains(&sampling.min_p)
        {
            return Err("temperature must be nonnegative and top_p/min_p must be in [0,1]".into());
        }

        let mut headers = headers.clone();
        if action == Action::Prewarm {
            let prewarm: qwen4_server::live_server::protocol::PrewarmRequest =
                serde_json::from_slice(body).map_err(|e| e.to_string())?;
            if prewarm.zdr || prewarm.cache_ttl_secs == Some(0) {
                return Err("prewarm requires cache writes".into());
            }
            for (name, value) in [
                ("x-perence-tenant-id", prewarm.tenant_id),
                (
                    "x-perence-cache-ttl-sec",
                    prewarm.cache_ttl_secs.map(|v| v.to_string()),
                ),
            ] {
                if let Some(v) = value {
                    if field(&headers, name).is_some_and(|existing| existing != v)
                        || v.trim().is_empty()
                    {
                        return Err(format!("ambiguous {name}"));
                    }
                    headers.insert(name, v.parse().map_err(|_| format!("invalid {name}"))?);
                }
            }
        }
        let pairs = || {
            headers
                .iter()
                .filter_map(|(k, v)| v.to_str().ok().map(|v| (k.as_str(), v)))
        };
        let ext = &DefaultRequestExtension;
        let envelope = if body.windows(13).any(|w| w == b"cache_control") {
            parse_request_envelope_with_ext(pairs(), body, ext)
        } else {
            qwen4_server::RequestEnvelope::parse_with_ext(
                pairs(),
                Some(&req.to_contract_value()),
                ext,
            )
        };
        let admission = EngineAdmission::new_with_ext(envelope, pairs(), ext, |_, _| {
            RunAdmission::Live(Default::default())
        });
        let tenant = admission.tenant_id();
        let user = req.user.as_deref().filter(|s| !s.is_empty());
        let run = admission
            .run_id()
            .or_else(|| req.prompt_cache_key.as_ref().and_then(Value::as_str))
            .unwrap_or_default();
        let mut ticket = RunGeneration::default();
        let scope = (!no_store
            && admission.cache_read
            && admission.cache_key.is_none()
            && !(tenant.is_some() && user.is_some()))
        .then(|| scope_key(&headers, tenant, user, run))
        .filter(|k| match self.fence.admit(k, "", Instant::now()) {
            RunAdmission::Deleted => false,
            RunAdmission::Live(stamp) => {
                ticket = stamp;
                true
            }
        });
        let header_budget = parse_thinking_budget_header_with_ext(pairs(), ext)?;
        let mut tools = req.active_tools()?;
        let rf = req.response_format.as_ref();
        let schema = match rf.and_then(|v| v.get("type")).and_then(Value::as_str) {
            Some("text") => None,
            Some("json_schema") => {
                let shape = rf
                    .and_then(|v| v.pointer("/json_schema/schema"))
                    .filter(|v| v.is_object() || v.is_boolean())
                    .ok_or("response_format.json_schema.schema is required")?;
                Some(SchemaNode::from_json_schema(shape))
            }
            Some("json_object") => extract_response_format_schema(rf).map(|s| (*s).clone()),
            None if rf.is_none() => None,
            _ => return Err("unsupported response_format".into()),
        };
        let opts = ChatEncodeOptions {
            add_generation_prompt: action == Action::Generate,
            enable_thinking: req.effective_enable_thinking(),
            reasoning_effort: req.effective_reasoning_effort(),
            preserve_thinking: req.effective_preserve_thinking(),
            tool_choice: req.tool_choice()?,
        };
        append_json_schema_instruction(&mut req.messages, rf);
        let encoded = Qwen4ChatEncoder::encode_segments(
            &req.messages,
            (!tools.is_empty()).then_some(tools.as_slice()),
            &opts,
        )?;
        let thinking_open = encoded.effective_effort.is_thinking_enabled();
        let thinking = clamp_default_thinking_budget_for_request(
            resolve_thinking_budget(encoded.effective_effort, req.thinking_budget, header_budget),
            max_tokens,
            schema.is_some(),
            !tools.is_empty(),
            req.thinking_budget.is_some() || header_budget.is_some(),
        );
        if schema.is_some() {
            tools.clear();
        }
        let stops = req.stop.map(|s| s.into_vec()).unwrap_or_default();
        let consumer = TokenStreamConsumer::new(self.tok.clone(), stops, thinking_open, &tools);
        let (response, rx) = responses();
        let usage = req.stream_options.is_some_and(|v| v.include_usage);
        let cache_write = scope.is_some() && admission.cache_write;
        let ttl = admission
            .cache_ttl()
            .filter(|_| cache_write)
            .map(|t| requested.map_or(t, |seconds| t.min(Duration::from_secs(seconds))));
        let mut job = Job {
            action,
            tokens: encoded.to_tokens(&self.tok),
            sampling,
            max_tokens: if action == Action::Prewarm {
                0
            } else {
                max_tokens
            },
            grammar: None,
            scope,
            cache_write,
            ttl,
            thinking,
            thinking_open,
            images: Vec::new(),
            visual: None,
            response,
        };
        if !encoded.images.is_empty() {
            let policy = VisionUrlPolicy::from_env();
            let mut inputs = ImageInputs(Vec::with_capacity(encoded.images.len()));
            for image in &encoded.images {
                inputs
                    .0
                    .push(resolve_image_input(&image.url, &policy).map_err(|e| e.to_string())?);
            }
            let mut digest = job.scope.as_ref().map(|_| Sha256::new());
            let mut patches = 0;
            for input in &inputs.0 {
                let VisionImageInput::Bytes { bytes, .. } = input else {
                    return Err("image reference requires image bytes".into());
                };
                if let Some(h) = &mut digest {
                    h.update(bytes.len().to_le_bytes());
                    h.update(bytes);
                }
                let image = crate::resize::prepare(bytes).map_err(|e| e.to_string())?;
                patches += image.grid_thw.1 * image.grid_thw.2 / 4;
                job.images.push(image);
                if patches > 8192 {
                    return Err("image buffer exhausted".into());
                }
            }
            job.visual = digest.map(|h| h.finalize().into());
            let grids = job.images.iter().map(|i| i.grid_thw).collect::<Vec<_>>();
            let expanded =
                expand_image_pad_tokens(&job.tokens, &grids, IMAGE_PAD_ID, VIT_SPATIAL_MERGE_SIZE)?;
            job.tokens.zeroize();
            job.tokens = expanded;
        }
        if job.tokens.is_empty() || job.tokens.len() >= self.max_seq_len {
            return Err(format!(
                "prompt length {} is outside the context limit of {}",
                job.tokens.len(),
                self.max_seq_len
            ));
        }
        let generation = Generation::new(
            &job,
            rx,
            consumer,
            req.stream,
            usage,
            self.tok.as_ref(),
            self.model,
        );
        Ok((
            Prepared {
                job,
                ticket,
                schema,
            },
            generation,
        ))
    }

    fn mask_cache(
        self: &Arc<Self>,
        masks: &mut Masks,
        key: (String, u64),
        ttl: Duration,
    ) -> SharedMaskCache {
        let now = Instant::now();
        let deadline = now + ttl;
        if let Some(entry) = masks.get(&key)
            && entry.deadline > now
            && entry.deadline <= deadline
        {
            return entry.data.clone();
        }
        if masks.len() >= 16
            && !masks.contains_key(&key)
            && let Some((old, _)) = masks.iter().min_by_key(|(_, v)| v.deadline)
        {
            masks.remove(&old.clone());
        }
        let server = Arc::downgrade(self);
        let expire_key = key.clone();
        let timer = tokio::spawn(async move {
            tokio::time::sleep_until(deadline.into()).await;
            if let Some(server) = server.upgrade() {
                let mut lock = server
                    .masks
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if lock
                    .get(&expire_key)
                    .is_some_and(|m| m.deadline <= Instant::now())
                {
                    lock.remove(&expire_key);
                }
            }
        })
        .abort_handle();
        let data: SharedMaskCache = Arc::default();
        masks.insert(
            key,
            Retained {
                data: data.clone(),
                deadline,
                timer,
            },
        );
        data
    }

    pub fn submit(self: &Arc<Self>, permit: mpsc::Permit<'_, Job>, prepared: Prepared) {
        let Prepared {
            mut job,
            ticket,
            schema,
        } = prepared;
        let mut masks = self
            .masks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(scope) = job.scope.as_deref() {
            if job.action == Action::Delete {
                self.fence.delete(scope, "", Instant::now());
                self.fence.prune_expired(Instant::now());
                masks.retain(|(s, _), _| s != scope);
            } else if !self.fence.admits(scope, "", ticket) {
                if job.action == Action::Prewarm {
                    let _ = job.response.send(Event::Error("run deleted".into()));
                    return;
                }
                job.scope = None;
                job.visual.zeroize();
                job.cache_write = false;
                job.ttl = None;
            }
        }
        job.grammar = schema.map(|shape| {
            let shared = match (&job.scope, job.ttl) {
                (Some(bucket), Some(ttl)) => {
                    self.mask_cache(&mut masks, (bucket.clone(), shape.content_hash()), ttl)
                }
                _ => Arc::default(),
            };
            JsonGrammarState::new_with_shared_cache(
                shape,
                job.thinking_open,
                self.tok.think_close_id(),
                shared,
            )
        });
        permit.send(job);
    }

    pub async fn enqueue(self: &Arc<Self>, prepared: Prepared) -> Result<(), String> {
        let permit = self
            .tx
            .reserve()
            .await
            .map_err(|_| "inference worker unavailable")?;
        self.submit(permit, prepared);
        Ok(())
    }

    pub fn delete_job(
        &self,
        headers: &HeaderMap,
        run: &str,
        response: Replies,
    ) -> Result<Prepared, String> {
        validate_headers(headers)?;
        let tenant =
            field(headers, "x-perence-tenant-id").ok_or("x-perence-tenant-id is required")?;
        let scope = scope_key(headers, Some(tenant), None, run);
        Ok(Prepared {
            ticket: RunGeneration::default(),
            schema: None,
            job: Job {
                action: Action::Delete,
                tokens: vec![],
                sampling: Default::default(),
                max_tokens: 0,
                grammar: None,
                scope: Some(scope),
                cache_write: false,
                ttl: None,
                thinking: None,
                thinking_open: false,
                images: vec![],
                visual: None,
                response,
            },
        })
    }
}
