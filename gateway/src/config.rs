use std::fs;
use std::path::Path;

use serde::Deserialize;
use thiserror::Error;

#[derive(Debug, Clone, Deserialize)]
pub struct AppConfig {
    pub server: ServerConfig,
    pub inference: InferenceConfig,
    pub baseline_py: BaselinePyConfig,
    pub batcher: BatcherConfig,
    pub firewall: FirewallConfig,
    pub cache: CacheConfig,
    pub router: RouterConfig,
    pub budget: BudgetConfig,
    pub resilience: ResilienceConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub request_timeout_ms: u64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct InferenceConfig {
    pub model_path: String,
    pub tokenizer_path: String,
    pub max_seq_len: usize,
    pub intra_op_threads: usize,
    pub inter_op_threads: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BaselinePyConfig {
    pub host: String,
    pub port: u16,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BatcherConfig {
    pub max_batch_size: usize,
    pub batch_window_ms: u64,
    pub max_queue_size: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct FirewallConfig {
    pub enabled: bool,
    pub block_patterns: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CacheConfig {
    pub max_entries: usize,
    pub ttl_secs: u64,
    pub similarity_threshold: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LocalRouteConfig {
    pub intent: String,
    pub prototype: String,
    pub response: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ProviderConfig {
    pub name: String,
    pub endpoint: String,
    pub model: String,
    pub api_key_env: String,
    pub timeout_ms: u64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RouterConfig {
    pub local_route_threshold: f32,
    pub local_routes: Vec<LocalRouteConfig>,
    pub primary_provider: ProviderConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BudgetConfig {
    pub capacity_tokens: f64,
    pub refill_tokens_per_sec: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ResilienceConfig {
    pub failure_threshold: u32,
    pub reset_timeout_ms: u64,
    pub hedge_delay_ms: u64,
    pub fallback_provider: Option<ProviderConfig>,
}

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("failed to read configuration file: {0}")]
    Io(#[from] std::io::Error),
    #[error("failed to parse configuration YAML: {0}")]
    Parse(#[from] serde_yaml::Error),
    #[error("configuration validation error: {0}")]
    Validation(String),
}

pub fn load_config(path: &str) -> Result<AppConfig, ConfigError> {
    let contents = fs::read_to_string(path)?;
    let cfg: AppConfig = serde_yaml::from_str(&contents)?;

    if cfg.server.port == 0 {
        return Err(ConfigError::Validation(
            "server.port must be greater than 0".to_string(),
        ));
    }

    if cfg.server.request_timeout_ms == 0 {
        return Err(ConfigError::Validation(
            "server.request_timeout_ms must be greater than 0".to_string(),
        ));
    }

    if cfg.inference.max_seq_len == 0 {
        return Err(ConfigError::Validation(
            "inference.max_seq_len must be greater than 0".to_string(),
        ));
    }

    if cfg.inference.intra_op_threads == 0 || cfg.inference.inter_op_threads == 0 {
        return Err(ConfigError::Validation(
            "inference.intra_op_threads and inference.inter_op_threads must be greater than 0"
                .to_string(),
        ));
    }

    if !Path::new(&cfg.inference.model_path).exists() {
        return Err(ConfigError::Validation(format!(
            "inference.model_path does not exist: {}",
            cfg.inference.model_path
        )));
    }

    if !Path::new(&cfg.inference.tokenizer_path).exists() {
        return Err(ConfigError::Validation(format!(
            "inference.tokenizer_path does not exist: {}",
            cfg.inference.tokenizer_path
        )));
    }

    if cfg.batcher.max_batch_size == 0
        || cfg.batcher.batch_window_ms == 0
        || cfg.batcher.max_queue_size == 0
    {
        return Err(ConfigError::Validation(
            "batcher.max_batch_size, batcher.batch_window_ms, and batcher.max_queue_size must be greater than 0"
                .to_string(),
        ));
    }

    if cfg.cache.max_entries == 0 || cfg.cache.ttl_secs == 0 {
        return Err(ConfigError::Validation(
            "cache.max_entries and cache.ttl_secs must be greater than 0".to_string(),
        ));
    }

    if !(cfg.cache.similarity_threshold > 0.0 && cfg.cache.similarity_threshold <= 1.0) {
        return Err(ConfigError::Validation(
            "cache.similarity_threshold must be in (0.0, 1.0]".to_string(),
        ));
    }

    if !(cfg.router.local_route_threshold > 0.0 && cfg.router.local_route_threshold <= 1.0) {
        return Err(ConfigError::Validation(
            "router.local_route_threshold must be in (0.0, 1.0]".to_string(),
        ));
    }

    if cfg.router.primary_provider.endpoint.is_empty() {
        return Err(ConfigError::Validation(
            "router.primary_provider.endpoint cannot be empty".to_string(),
        ));
    }

    if cfg.router.primary_provider.timeout_ms == 0 {
        return Err(ConfigError::Validation(
            "router.primary_provider.timeout_ms must be greater than 0".to_string(),
        ));
    }

    if cfg.budget.capacity_tokens <= 0.0 || cfg.budget.refill_tokens_per_sec <= 0.0 {
        return Err(ConfigError::Validation(
            "budget.capacity_tokens and budget.refill_tokens_per_sec must be greater than 0.0"
                .to_string(),
        ));
    }

    if cfg.resilience.failure_threshold == 0
        || cfg.resilience.reset_timeout_ms == 0
        || cfg.resilience.hedge_delay_ms == 0
    {
        return Err(ConfigError::Validation(
            "resilience.failure_threshold, resilience.reset_timeout_ms, and resilience.hedge_delay_ms must be greater than 0"
                .to_string(),
        ));
    }

    Ok(cfg)
}
