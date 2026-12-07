use crate::fixtures::{canned_web_search, tool_parameter_schema};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolServerConfig {
    pub seed: u64,
    pub web_search_min_ms: u64,
    pub web_search_max_ms: u64,
    /// Scales real wall-clock sleep duration (1.0 in live runs, 0.0 in fast unit tests).
    /// Simulated latency reported in logs always reflects the unscaled seeded value.
    pub sleep_scale: f64,
}

impl ToolServerConfig {
    pub fn for_seed(seed: u64) -> Self {
        Self {
            seed,
            web_search_min_ms: 300,
            web_search_max_ms: 1500,
            sleep_scale: 1.0,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ListingRecord {
    pub listing_id: String,
    pub fields: BTreeMap<String, Value>,
    pub submitted_for_review: bool,
    pub review_ticket_id: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CaseRecord {
    pub case_id: String,
    pub requested_documents: Vec<String>,
    pub reasons: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallLogEntry {
    pub seq: u64,
    pub session_id: String,
    pub turn_index: usize,
    pub tool_name: String,
    pub arguments: Value,
    pub schema_valid: bool,
    pub validation_errors: Vec<String>,
    pub simulated_latency_ms: u64,
    pub result: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolExecutionOutcome {
    pub schema_valid: bool,
    pub validation_errors: Vec<String>,
    pub simulated_latency_ms: u64,
    pub result: Value,
}

fn compiled_validators() -> &'static BTreeMap<&'static str, jsonschema::Validator> {
    static MAP: OnceLock<BTreeMap<&'static str, jsonschema::Validator>> = OnceLock::new();
    MAP.get_or_init(|| {
        let mut m = BTreeMap::new();
        for name in [
            "batch_update_listing",
            "get_listing",
            "web_search",
            "request_documents",
            "submit_for_review",
        ] {
            if let Some(schema) = tool_parameter_schema(name)
                && let Ok(v) = jsonschema::validator_for(&schema)
            {
                m.insert(name, v);
            }
        }
        m
    })
}

pub fn validate_tool_arguments(tool_name: &str, arguments: &Value) -> Result<(), Vec<String>> {
    let validators = compiled_validators();
    let Some(validator) = validators.get(tool_name) else {
        return Err(vec![format!("unknown tool '{tool_name}'")]);
    };
    let errors: Vec<String> = validator
        .iter_errors(arguments)
        .map(|e| e.to_string())
        .collect();
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

fn deterministic_latency_ms(
    seed: u64,
    session_id: &str,
    turn_index: usize,
    query: &str,
    min_ms: u64,
    max_ms: u64,
) -> u64 {
    let lo = min_ms.min(max_ms);
    let hi = min_ms.max(max_ms);
    let span = hi.saturating_sub(lo).saturating_add(1);
    let mut h = Sha256::new();
    h.update(b"threadline-web-search-latency-v1:");
    h.update(seed.to_le_bytes());
    h.update(session_id.as_bytes());
    h.update((turn_index as u64).to_le_bytes());
    h.update(query.as_bytes());
    let digest = h.finalize();
    let raw = u64::from_le_bytes(digest[..8].try_into().unwrap_or([0u8; 8]));
    lo + (raw % span)
}

#[derive(Default)]
struct ToolServerState {
    next_seq: u64,
    listings: BTreeMap<String, ListingRecord>,
    cases: BTreeMap<String, CaseRecord>,
    log: Vec<ToolCallLogEntry>,
}

pub struct ToolServer {
    config: ToolServerConfig,
    state: Mutex<ToolServerState>,
}

impl ToolServer {
    pub fn new(config: ToolServerConfig) -> Self {
        // Eagerly compile validators on startup so validation never pays compile cost mid-run.
        let _ = compiled_validators();
        Self {
            config,
            state: Mutex::new(ToolServerState::default()),
        }
    }

    pub async fn execute(
        &self,
        session_id: &str,
        turn_index: usize,
        tool_name: &str,
        arguments: Value,
    ) -> ToolExecutionOutcome {
        let validation = validate_tool_arguments(tool_name, &arguments);
        if let Err(errors) = validation {
            let result = json!({
                "ok": false,
                "error": "schema_validation_failed",
                "details": errors
            });
            self.record_log(ToolCallLogEntry {
                seq: 0,
                session_id: session_id.to_string(),
                turn_index,
                tool_name: tool_name.to_string(),
                arguments,
                schema_valid: false,
                validation_errors: errors.clone(),
                simulated_latency_ms: 0,
                result: result.clone(),
            });
            return ToolExecutionOutcome {
                schema_valid: false,
                validation_errors: errors,
                simulated_latency_ms: 0,
                result,
            };
        }

        let mut simulated_latency_ms = 0u64;
        if tool_name == "web_search" {
            let query = arguments
                .get("query")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            simulated_latency_ms = deterministic_latency_ms(
                self.config.seed,
                session_id,
                turn_index,
                query,
                self.config.web_search_min_ms,
                self.config.web_search_max_ms,
            );
            let sleep_ms = ((simulated_latency_ms as f64) * self.config.sleep_scale.max(0.0))
                .round() as u64;
            if sleep_ms > 0 {
                tokio::time::sleep(Duration::from_millis(sleep_ms)).await;
            }
        }

        let result = {
            let mut st = self.state.lock().expect("tool server lock");
            match tool_name {
                "batch_update_listing" => {
                    let listing_id = arguments["listing_id"].as_str().unwrap_or("").to_string();
                    let updates = arguments["updates"].as_object();
                    let rec = st
                        .listings
                        .entry(listing_id.clone())
                        .or_insert_with(|| ListingRecord {
                            listing_id: listing_id.clone(),
                            ..Default::default()
                        });
                    let mut updated_fields = Vec::new();
                    if let Some(map) = updates {
                        for (k, v) in map {
                            rec.fields.insert(k.clone(), v.clone());
                            updated_fields.push(k.clone());
                        }
                    }
                    updated_fields.sort();
                    json!({
                        "ok": true,
                        "listing_id": listing_id,
                        "updated_fields": updated_fields,
                        "updated_count": updated_fields.len(),
                        "listing": rec
                    })
                }
                "get_listing" => {
                    let listing_id = arguments["listing_id"].as_str().unwrap_or("");
                    if let Some(rec) = st.listings.get(listing_id) {
                        json!({
                            "ok": true,
                            "listing": rec
                        })
                    } else {
                        json!({
                            "ok": false,
                            "error": "listing_not_found",
                            "listing_id": listing_id
                        })
                    }
                }
                "web_search" => {
                    let query = arguments["query"].as_str().unwrap_or("");
                    let max_results = arguments
                        .get("max_results")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(3) as usize;
                    let items = canned_web_search(query, max_results);
                    json!({
                        "ok": true,
                        "query": query,
                        "simulated_latency_ms": simulated_latency_ms,
                        "results": items
                    })
                }
                "request_documents" => {
                    let case_id = arguments["case_id"].as_str().unwrap_or("").to_string();
                    let reason = arguments["reason"].as_str().unwrap_or("").to_string();
                    let docs: Vec<String> = arguments["requested_documents"]
                        .as_array()
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|v| v.as_str().map(String::from))
                                .collect()
                        })
                        .unwrap_or_default();
                    let rec = st
                        .cases
                        .entry(case_id.clone())
                        .or_insert_with(|| CaseRecord {
                            case_id: case_id.clone(),
                            ..Default::default()
                        });
                    for d in &docs {
                        if !rec.requested_documents.contains(d) {
                            rec.requested_documents.push(d.clone());
                        }
                    }
                    rec.reasons.push(reason.clone());
                    json!({
                        "ok": true,
                        "case_id": case_id,
                        "requested_documents": rec.requested_documents,
                        "status": "awaiting_customer_documents"
                    })
                }
                "submit_for_review" => {
                    let listing_id = arguments["listing_id"].as_str().unwrap_or("").to_string();
                    let ticket = format!("REV-{listing_id}");
                    let rec = st
                        .listings
                        .entry(listing_id.clone())
                        .or_insert_with(|| ListingRecord {
                            listing_id: listing_id.clone(),
                            ..Default::default()
                        });
                    rec.submitted_for_review = true;
                    rec.review_ticket_id = Some(ticket.clone());
                    json!({
                        "ok": true,
                        "listing_id": listing_id,
                        "submitted": true,
                        "review_ticket_id": ticket
                    })
                }
                _ => json!({
                    "ok": false,
                    "error": "unknown_tool"
                }),
            }
        };

        self.record_log(ToolCallLogEntry {
            seq: 0,
            session_id: session_id.to_string(),
            turn_index,
            tool_name: tool_name.to_string(),
            arguments,
            schema_valid: true,
            validation_errors: Vec::new(),
            simulated_latency_ms,
            result: result.clone(),
        });

        ToolExecutionOutcome {
            schema_valid: true,
            validation_errors: Vec::new(),
            simulated_latency_ms,
            result,
        }
    }

    fn record_log(&self, mut entry: ToolCallLogEntry) {
        let mut st = self.state.lock().expect("tool server lock");
        entry.seq = st.next_seq;
        st.next_seq += 1;
        st.log.push(entry);
    }

    pub fn call_log(&self) -> Vec<ToolCallLogEntry> {
        self.state.lock().expect("tool server lock").log.clone()
    }

    pub fn listing(&self, listing_id: &str) -> Option<ListingRecord> {
        self.state
            .lock()
            .expect("tool server lock")
            .listings
            .get(listing_id)
            .cloned()
    }

    pub fn case(&self, case_id: &str) -> Option<CaseRecord> {
        self.state
            .lock()
            .expect("tool server lock")
            .cases
            .get(case_id)
            .cloned()
    }
}
