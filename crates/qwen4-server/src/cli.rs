use std::net::SocketAddr;
use std::path::PathBuf;

use qwen4_core::{DEFAULT_MAX_CONTEXT_TOKENS, EngineRole, KvCacheDType};
use thiserror::Error;

pub const DEFAULT_BIND_ADDR: &str = "127.0.0.1:8896";
pub const DEFAULT_MAX_CONCURRENCY: usize = 16;
pub const DEFAULT_CHUNK_SIZE: usize = 8_192;
pub const DEFAULT_ENGRAM_MMAP_BUDGET_MB: usize = 2048;
pub const DEFAULT_OOM_GUARD_MB: usize = 4096;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum CliError {
    #[error("invalid --role `{0}`: expected prefill, decode, router, or hybrid")]
    InvalidRole(String),
    #[error("unsupported --kv-cache-dtype `{0}`: only bf16 and fp8 are allowed")]
    InvalidKvCacheDtype(String),
    #[error("invalid --bind address `{0}`")]
    InvalidBindAddr(String),
    #[error("invalid numeric value `{value}` for `{flag}`")]
    InvalidNumber { flag: String, value: String },
    #[error("missing value for `{0}`")]
    MissingValue(String),
    #[error("unknown argument `{0}`")]
    UnknownFlag(String),
    #[error("help requested")]
    HelpRequested,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliArgs {
    pub role: EngineRole,
    pub bind: SocketAddr,
    pub model_path: Option<PathBuf>,
    pub draft_model_path: Option<PathBuf>,
    pub kv_cache_dtype: KvCacheDType,
    pub max_context: usize,
    pub max_concurrency: usize,
    pub chunk_size: usize,
    pub peer_rdma_addr: Option<String>,
    pub engram_mmap_budget_mb: usize,
    pub oom_guard_mb: usize,
    pub demo_tiny: bool,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            role: EngineRole::Hybrid,
            bind: DEFAULT_BIND_ADDR.parse().expect("valid default socket addr"),
            model_path: None,
            draft_model_path: None,
            kv_cache_dtype: KvCacheDType::FP8E4M3,
            max_context: DEFAULT_MAX_CONTEXT_TOKENS,
            max_concurrency: DEFAULT_MAX_CONCURRENCY,
            chunk_size: DEFAULT_CHUNK_SIZE,
            peer_rdma_addr: None,
            engram_mmap_budget_mb: DEFAULT_ENGRAM_MMAP_BUDGET_MB,
            oom_guard_mb: DEFAULT_OOM_GUARD_MB,
            demo_tiny: false,
        }
    }
}

impl CliArgs {
    pub fn parse() -> Result<Self, CliError> {
        Self::parse_from(std::env::args().skip(1))
    }

    pub fn parse_from<I, S>(args: I) -> Result<Self, CliError>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let mut parsed = Self::default();
        let mut iter = args.into_iter().map(Into::into);

        while let Some(raw) = iter.next() {
            if raw == "-h" || raw == "--help" {
                return Err(CliError::HelpRequested);
            }

            let (flag, inline_val) = match raw.split_once('=') {
                Some((f, v)) => (f.to_string(), Some(v.to_string())),
                None => (raw, None),
            };

            let next_val = |flag_name: &str,
                            inline: Option<String>,
                            it: &mut dyn Iterator<Item = String>|
             -> Result<String, CliError> {
                match inline {
                    Some(v) if !v.is_empty() => Ok(v),
                    Some(_) => Err(CliError::MissingValue(flag_name.to_string())),
                    None => it
                        .next()
                        .ok_or_else(|| CliError::MissingValue(flag_name.to_string())),
                }
            };

            match flag.as_str() {
                "--role" => {
                    let val = next_val("--role", inline_val, &mut iter)?;
                    parsed.role = parse_role(&val)?;
                }
                "--bind" => {
                    let val = next_val("--bind", inline_val, &mut iter)?;
                    parsed.bind = val
                        .parse::<SocketAddr>()
                        .map_err(|_| CliError::InvalidBindAddr(val))?;
                }
                "--model-path" => {
                    let val = next_val("--model-path", inline_val, &mut iter)?;
                    parsed.model_path = Some(PathBuf::from(val));
                }
                "--draft-model-path" => {
                    let val = next_val("--draft-model-path", inline_val, &mut iter)?;
                    parsed.draft_model_path = Some(PathBuf::from(val));
                }
                "--kv-cache-dtype" => {
                    let val = next_val("--kv-cache-dtype", inline_val, &mut iter)?;
                    parsed.kv_cache_dtype = parse_kv_cache_dtype(&val)?;
                }
                "--max-context" => {
                    let val = next_val("--max-context", inline_val, &mut iter)?;
                    parsed.max_context = parse_positive_usize("--max-context", &val)?;
                }
                "--max-concurrency" => {
                    let val = next_val("--max-concurrency", inline_val, &mut iter)?;
                    parsed.max_concurrency = parse_positive_usize("--max-concurrency", &val)?;
                }
                "--chunk-size" => {
                    let val = next_val("--chunk-size", inline_val, &mut iter)?;
                    parsed.chunk_size = parse_positive_usize("--chunk-size", &val)?;
                }
                "--peer-rdma-addr" => {
                    let val = next_val("--peer-rdma-addr", inline_val, &mut iter)?;
                    parsed.peer_rdma_addr = Some(val);
                }
                "--engram-mmap-budget-mb" => {
                    let val = next_val("--engram-mmap-budget-mb", inline_val, &mut iter)?;
                    parsed.engram_mmap_budget_mb =
                        parse_usize("--engram-mmap-budget-mb", &val)?;
                }
                "--oom-guard-mb" => {
                    let val = next_val("--oom-guard-mb", inline_val, &mut iter)?;
                    parsed.oom_guard_mb = parse_usize("--oom-guard-mb", &val)?;
                }
                "--demo-tiny" => {
                    parsed.demo_tiny = true;
                }
                _ => return Err(CliError::UnknownFlag(flag)),
            }
        }

        Ok(parsed)
    }

    pub fn usage() -> &'static str {
        "spark-qwen4-1p1d server\n\
         FLAGS:\n  \
         --role prefill|decode|router|hybrid\n  \
         --bind <IP:PORT> (default 127.0.0.1:8896)\n  \
         --model-path <PATH>\n  \
         --draft-model-path <PATH>\n  \
         --kv-cache-dtype bf16|fp8 (default fp8)\n  \
         --max-context <TOKENS> (default 300000)\n  \
         --max-concurrency <STREAMS> (default 16)\n  \
         --chunk-size <TOKENS> (default 8192)\n  \
         --peer-rdma-addr <ADDR>\n  \
         --engram-mmap-budget-mb <MB> (default 2048)\n  \
         --oom-guard-mb <MB> (default 4096)\n  \
         --demo-tiny (launch real synthetic tiny Qwen4+DFlash2+RDMA engine for smoke testing)"
    }
}

fn parse_role(raw: &str) -> Result<EngineRole, CliError> {
    match raw.to_ascii_lowercase().as_str() {
        "prefill" => Ok(EngineRole::Prefill),
        "decode" => Ok(EngineRole::Decode),
        "router" => Ok(EngineRole::Router),
        "hybrid" => Ok(EngineRole::Hybrid),
        _ => Err(CliError::InvalidRole(raw.to_string())),
    }
}

fn parse_kv_cache_dtype(raw: &str) -> Result<KvCacheDType, CliError> {
    match raw.to_ascii_lowercase().as_str() {
        "bf16" => Ok(KvCacheDType::BF16),
        "fp8" | "fp8e4m3" => Ok(KvCacheDType::FP8E4M3),
        _ => Err(CliError::InvalidKvCacheDtype(raw.to_string())),
    }
}

fn parse_usize(flag: &str, raw: &str) -> Result<usize, CliError> {
    raw.parse::<usize>().map_err(|_| CliError::InvalidNumber {
        flag: flag.to_string(),
        value: raw.to_string(),
    })
}

fn parse_positive_usize(flag: &str, raw: &str) -> Result<usize, CliError> {
    let val = parse_usize(flag, raw)?;
    if val == 0 {
        return Err(CliError::InvalidNumber {
            flag: flag.to_string(),
            value: raw.to_string(),
        });
    }
    Ok(val)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_nvfp4_kv_cache_dtype() {
        let err = CliArgs::parse_from(["--kv-cache-dtype", "nvfp4"]).unwrap_err();
        assert_eq!(err, CliError::InvalidKvCacheDtype("nvfp4".to_string()));
    }

    #[test]
    fn parses_bf16_and_fp8_kv_cache_dtypes() {
        let bf16 = CliArgs::parse_from(["--kv-cache-dtype", "bf16"]).unwrap();
        assert_eq!(bf16.kv_cache_dtype, KvCacheDType::BF16);

        let fp8 = CliArgs::parse_from(["--kv-cache-dtype=fp8"]).unwrap();
        assert_eq!(fp8.kv_cache_dtype, KvCacheDType::FP8E4M3);
    }

    #[test]
    fn parses_all_1p1d_roles_and_flags() {
        for (raw, expected) in [
            ("prefill", EngineRole::Prefill),
            ("decode", EngineRole::Decode),
            ("router", EngineRole::Router),
            ("hybrid", EngineRole::Hybrid),
        ] {
            let parsed = CliArgs::parse_from([
                "--role",
                raw,
                "--bind",
                "0.0.0.0:9001",
                "--model-path",
                "/models/qwen4",
                "--draft-model-path",
                "/models/dflash2",
                "--kv-cache-dtype",
                "fp8",
                "--max-context",
                "300000",
                "--max-concurrency",
                "16",
                "--peer-rdma-addr",
                "10.0.0.2:7000",
                "--engram-mmap-budget-mb",
                "2048",
                "--oom-guard-mb",
                "4096",
            ])
            .unwrap();

            assert_eq!(parsed.role, expected);
            assert_eq!(parsed.bind, "0.0.0.0:9001".parse().unwrap());
            assert_eq!(parsed.model_path, Some(PathBuf::from("/models/qwen4")));
            assert_eq!(
                parsed.draft_model_path,
                Some(PathBuf::from("/models/dflash2"))
            );
            assert_eq!(parsed.kv_cache_dtype, KvCacheDType::FP8E4M3);
            assert_eq!(parsed.max_context, 300_000);
            assert_eq!(parsed.max_concurrency, 16);
            assert_eq!(parsed.peer_rdma_addr.as_deref(), Some("10.0.0.2:7000"));
            assert_eq!(parsed.engram_mmap_budget_mb, 2048);
            assert_eq!(parsed.oom_guard_mb, 4096);
        }
    }

    #[test]
    fn defaults_match_spark_1p1d_budget() {
        let parsed = CliArgs::parse_from(Vec::<String>::new()).unwrap();
        assert_eq!(parsed.role, EngineRole::Hybrid);
        assert_eq!(parsed.bind, "127.0.0.1:8896".parse().unwrap());
        assert_eq!(parsed.kv_cache_dtype, KvCacheDType::FP8E4M3);
        assert!(CliArgs::usage().contains("(default fp8)"));
        assert_eq!(parsed.max_context, 300_000);
        assert_eq!(parsed.max_concurrency, 16);
        assert_eq!(parsed.chunk_size, 8_192);
        assert_eq!(parsed.engram_mmap_budget_mb, 2048);
        assert_eq!(parsed.oom_guard_mb, 4096);
    }
}
